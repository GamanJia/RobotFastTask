"""Select an inference accelerator only if warm end-to-end actions are exact for both experts."""
from statistics import median
import time
import numpy as np


def choose_accelerator(net, method, infer, probes, switch, restore):
    if net.stack != "flux2":
        raise ValueError("Cloth accelerators require FLUX.2")
    targets = {"full": (net,"infer_action"),"graph": (net.mot,"prefill_flux2_video_cache"),
               "vae": (net.vae,"encode"),
               "compile": (net.mot,"forward_action_with_video_cache")}
    owner, key = targets[method]
    eager = getattr(owner,key)

    def measure():
        values, times = [], []
        for expert, obs, steps, prompt in probes:
            switch(expert)
            start = time.perf_counter()
            values.append(infer(obs,steps,prompt).copy())
            times.append(1000*(time.perf_counter()-start))
        return values,times

    report = dict(method=method,enabled=False)
    try:
        measure()
        expected, baseline = measure()
        graph = None
        if method == "full":
            from cloth_flux_graph import ClothFluxGraph
            graph = optimized = ClothFluxGraph(net,eager)
        elif method == "compile":
            import torch
            optimized = torch.compile(eager,dynamic=False,fullgraph=False)
        else:
            from soft_prefill_graph import PrefillGraph
            if method == "vae":
                graph = PrefillGraph(lambda image:eager(image))
                def optimized(image):
                    return graph(image=image)
            else:
                graph = optimized = PrefillGraph(eager)
        setattr(owner,key,optimized)
        captured,cold = measure()
        actual,warm = measure()
        exact = all(np.array_equal(a,b) and np.isfinite(b).all()
                    for group in (captured,actual) for a,b in zip(expected,group,strict=True))
        report.update(exact=exact,baseline_ms=baseline,capture_ms=cold,repeat_ms=warm)
        captured_all = graph is None or (graph.replays==2*len(probes) and graph.eager_fallbacks==0)
        report["enabled"] = exact and captured_all and median(warm)<median(baseline)
    except (RuntimeError,ValueError,AttributeError,TypeError,NotImplementedError) as exc:
        report["fallback_reason"] = str(exc)[:800]
    finally:
        if not report["enabled"]:
            setattr(owner,key,eager)
        restore()
    return report
