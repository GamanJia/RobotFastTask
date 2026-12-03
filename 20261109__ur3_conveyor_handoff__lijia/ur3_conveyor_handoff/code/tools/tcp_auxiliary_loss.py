"""Native flow loss plus a small differentiable first-five TCP position objective."""
import numpy as np

PROFILE='native_tcp_first5_v1'
WEIGHT=.002
POSITION_SCALE_M=.01


def physical_actions(normalized, state, statistics):
    import jax.numpy as jnp
    a,s=statistics['actions'],statistics['state']
    alo=jnp.asarray(a['q01']);ar=jnp.asarray(a['q99'])-alo+1e-6
    slo=jnp.asarray(s['q01']);sr=jnp.asarray(s['q99'])-slo+1e-6
    result=(normalized[..., :14]+1)/2*ar+alo
    measured=(state[..., :14]+1)/2*sr+slo
    dims=jnp.array([0,1,2,3,4,5,7,8,9,10,11,12])
    return result.at[...,dims].add(measured[...,None,dims])


def position_penalty(predicted, target, geometry):
    """Smooth norm-Huber in metres; invariant to a fixed robot-base transform."""
    import jax.numpy as jnp
    from ag_jax_kinematics import forward
    losses=[]
    for start in [0,7]:
        a=forward(predicted[...,start:start+6],predicted[...,start+6],geometry)[...,:3,3]
        b=forward(target[...,start:start+6],target[...,start+6],geometry)[...,:3,3]
        square=jnp.sum(jnp.square((a-b)/POSITION_SCALE_M),axis=-1)
        losses.append(jnp.sqrt(1+square)-1)
    return (losses[0]+2*losses[1])/3


def training_loss(self,rng,observation,actions,statistics,geometry,*,weight=WEIGHT,outer_rng_split=False):
    import jax
    import jax.numpy as jnp
    from openpi.models import model as model_lib
    from openpi.models import pi0
    # Match the probability-zero feedback-control wrapper's RNG path exactly.
    if outer_rng_split:
        rng=jax.random.split(rng,3)[0]
    preprocess_rng,noise_rng,time_rng=jax.random.split(rng,3)
    observation=model_lib.preprocess_observation(preprocess_rng,observation,train=True)
    batch_shape=actions.shape[:-2]
    noise=jax.random.normal(noise_rng,actions.shape)
    time=jax.random.beta(time_rng,1.5,1,batch_shape)*.999+.001
    expanded=time[...,None,None]
    x_t=expanded*noise+(1-expanded)*actions
    u_t=noise-actions
    prefix,prefix_mask,prefix_ar=self.embed_prefix(observation)
    suffix,suffix_mask,suffix_ar,adarms=self.embed_suffix(observation,x_t,time)
    input_mask=jnp.concatenate([prefix_mask,suffix_mask],axis=1)
    ar_mask=jnp.concatenate([prefix_ar,suffix_ar],axis=0)
    attention=pi0.make_attn_mask(input_mask,ar_mask)
    positions=jnp.cumsum(input_mask,axis=1)-1
    (_,suffix_out),_=self.PaliGemma.llm([prefix,suffix],mask=attention,positions=positions,adarms_cond=[None,adarms])
    velocity=self.action_out_proj(suffix_out[:,-self.action_horizon:])
    native=jnp.mean(jnp.square(velocity-u_t),axis=-1)
    predicted_clean=x_t[:,:5]-expanded*velocity[:,:5]
    predicted=physical_actions(predicted_clean,observation.state,statistics)
    target=physical_actions(actions[:,:5],observation.state,statistics)
    auxiliary=position_penalty(predicted,target,geometry)
    # Native trainer averages all50 steps: preserve that native term and add
    # weight * mean(first5 TCP penalty), without diluting it by45 zero steps.
    return native+jnp.pad(auxiliary*weight*(self.action_horizon/5),((0,0),(0,self.action_horizon-5)))


def install(statistics,geometry,*,outer_rng_split=False):
    from openpi.models.pi0 import Pi0
    original=Pi0.compute_loss
    def compute_loss(self,rng,observation,actions,*,train=False):
        if not train:
            return original(self,rng,observation,actions,train=False)
        return training_loss(self,rng,observation,actions,statistics,geometry,outer_rng_split=outer_rng_split)
    Pi0.compute_loss=compute_loss
    return dict(profile=PROFILE,position_weight=WEIGHT,position_scale_m=POSITION_SCALE_M,
        tcp_loss='Smooth norm-Huber of USD-derived CAD midpoint error on first5 actions',
        side_weights=dict(left=1,right=2),native32_dimension50_step_flow_loss_preserved=True,
        original_normalization_and_delta_references=True,outer_rng_split_matches_zero_probability_control=outer_rng_split,
        no_new_parameters=True,inference_native=True,
        acceptance='All1004 heldout expert observations plus actual independent closed-loop grasp/release/flattening; not training loss alone')
