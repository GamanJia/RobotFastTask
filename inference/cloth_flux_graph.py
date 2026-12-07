import os
"""Graph the fixed-shape action-only FLUX.2 path, including the image encoder and all ODE steps."""
import torch
from soft_prefill_graph import PrefillGraph


class ClothFluxGraph:
    def __init__(self,net,eager):
        self.net=net
        self.eager=eager
        self.graphs={}
        self.eager_fallbacks=0

    @property
    def replays(self):
        return sum(g.replays for g in self.graphs.values())

    def forward(self,*,image,proprio,context,mask,noise,times,deltas):
        net=self.net
        text,mask=net._prepare_flux2_infer_text(None,context,mask)
        text,mask=net._append_proprio_to_context_if_enabled(context=text,context_mask=mask,proprio=proprio,
                                                             source="FLUX.2 action inference")
        ref,ids=net._encode_flux2_image_tokens(image,time_value=10.)
        append_history=getattr(net,"_flux2_reference_with_history",None)
        if append_history is not None:
            ref,ids=append_history(ref,ids,None)
        empty=ref.new_zeros(1,0,ref.shape[-1])
        empty_ids=ids.new_zeros(1,0,ids.shape[-1])
        video=net.video_expert.pre_dit(x=empty,timestep=ref.new_zeros((1,)),context=text,context_mask=mask,
                                       ref_image_hidden_states=ref,target_img_ids=empty_ids,ref_img_ids=ids)
        mask_params=dict(batch_size=1,txt_len=int(video["txt_len"]),cond_len=int(video["cond_len"]),target_len=0,
                         device=noise.device,text_attention_mask=video["text_mask"])
        kv=net.mot.prefill_flux2_video_cache(video_tokens=video["tokens"],video_freqs=video["freqs"],
                 video_t_mod=video["t_mod"],attention_mask=net._build_mot_attention_mask_flux2(action_len=0,**mask_params))
        full=net._build_mot_attention_mask_flux2(action_len=noise.shape[1],**mask_params)
        prefix=int(video["txt_len"])+int(video["cond_len"])
        action=noise
        for step,delta in zip(times,deltas,strict=True):
            t=net._scheduler_timestep_to_unit(step.expand(1).to(action),net.infer_action_scheduler)
            pre=net.action_expert.pre_dit(action_tokens=action,timestep=t)
            tokens=net.mot.forward_action_with_video_cache(action_tokens=pre["tokens"],action_freqs=None,
                    action_t_mod=pre["t_mod"],action_context_payload={"ids":pre["ids"]},video_kv_cache=kv,
                    attention_mask=full,video_seq_len=prefix)
            action=net.infer_action_scheduler.step(net.action_expert.post_dit(tokens,pre),delta,action)
        return action[0]

    def __call__(self,**kwargs):
        supported={"prompt","input_image","action_horizon","proprio","context","context_mask","num_inference_steps","seed","rand_device"}
        if (set(kwargs)!=supported or kwargs["prompt"] is not None or kwargs["rand_device"]!="cpu" or
            kwargs["seed"] is None or kwargs["proprio"] is None or kwargs["context"] is None or kwargs["context_mask"] is None):
            self.eager_fallbacks+=1
            return self.eager(**kwargs)
        net=self.net
        image=kwargs["input_image"]
        steps=kwargs["num_inference_steps"]
        horizon=kwargs["action_horizon"]
        # Match the reference's CPU float32 draw before copying and casting it to the action dtype.
        _fm = os.environ.get("IMAGEWAM_FLOW_MODE", "").strip().lower()
        if _fm == "zero":
            noise = torch.zeros((1, horizon, net.action_expert.action_dim), dtype=net.torch_dtype, device=net.device)
        else:
            noise = torch.randn((1, horizon, net.action_expert.action_dim), generator=torch.Generator(device="cpu").manual_seed(kwargs["seed"]),
                                dtype=torch.float32, device="cpu").to(device=net.device, dtype=net.torch_dtype)
            if _fm == "scale03":
                noise = 0.3 * noise
            elif _fm == "scale05":
                noise = 0.5 * noise
        key=(steps,horizon,tuple(image.shape),tuple(kwargs["context"].shape))
        if key not in self.graphs:
            graph=PrefillGraph(self.forward)
            self.graphs[key]=graph
            graph.schedule=net.infer_action_scheduler.build_inference_schedule(num_inference_steps=steps,device=net.device,
                                                                  dtype=net.torch_dtype,shift_override=None)
        graph=self.graphs[key]
        times,deltas=graph.schedule
        previous_fallbacks=graph.eager_fallbacks
        result=graph(image=image,proprio=kwargs["proprio"].to(device=net.device),context=kwargs["context"],
                     mask=kwargs["context_mask"],noise=noise,times=times,deltas=deltas)
        self.eager_fallbacks+=graph.eager_fallbacks-previous_fallbacks
        return {"action":result.detach().to(device="cpu",dtype=torch.float32)}
