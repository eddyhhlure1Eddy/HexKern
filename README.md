<p align="center">
  <img src="assets/snapdragon.png" alt="Snapdragon" width="420">
</p>

<p align="center">
  <img src="assets/kze-lab-banner.png" alt="KZE Lab" width="100%">
</p>

<p align="center"><sub>Independent project, not affiliated with or endorsed by Qualcomm. Snapdragon and Hexagon are trademarks of Qualcomm Incorporated.</sub></p>

## Demos

---

**2027-01-01 · V8**

Test platform: Snapdragon, Hexagon V79 and V81.

<p align="center">
  <img src="assets/v8-demo-20270101.gif" alt="V8 demo" width="360">
</p>

| In the video | Resolution | Batch of 4 | Per image |
| --- | --- | --- | --- |
| 0:05 | 512×512 | 4.44 s | 1.11 s |
| 0:13 | 512×768 | 5.81 s | 1.45 s |
| 0:23 | 768×1024 | 11.06 s | 2.77 s |
| 0:34 | 1024×1024 | 14.55 s | 3.64 s |

5 steps with SA-ODE. Per image is the batch time divided by 4. Clicks and waiting play at 3× speed; the times shown on screen are real.

---

## Open-Source Roadmap

| Release | Stars |
| --- | --- |
| Sparse LLM parallelism | Coming soon |
| Wi-Fi + Ethernet switch parallelism | 100 |
| Wi-Fi + Ethernet switch + NFC, three-rail parallelism | 200 |
| V7: full source, `.so` libraries, scheduler and UI | 210 |
| Dense LLM parallelism | 300 |
| MiniMax H3 Max parallelism | 500 |
| Blender Cycles in C++ with full NPU parallelism, 10-second rendering | 1000 |

- Everything else will be open-sourced over time, with no star goal.
- Model weights will be released alongside the repository as it grows.
- KH32 tensor weight models are being rolled out in a private repository. Conversion scripts will be updated over time.
- 3D models will be open-sourced freely as the star count grows.
- All results will be shown in this repository and added over time.
- Deployment requires experience. No deployment tutorial is provided.

## Credits

- Core concept: Eddy ([eddyhhlure1Eddy](https://github.com/eddyhhlure1Eddy))
- Core compilation: 1207
- Contributions to V5: Claude

## References

- New SA-ODE by eddyhhlure1Eddy, the sampler used in this repository: [`hf_sa_ode.h`](zimage/v8/host/engine/hf_sa_ode.h). It inherits from ODE LowStep and borrows from ComfyUI's SA-Solver. The original SA-Solver needs at least 7 steps and is slow. The new SA-ODE needs only 5 steps, with very high quality.
- SA-ODE and ODE LowStep samplers by eddyhhlure1Eddy: [ode-ComfyUI-WanVideoWrapper](https://github.com/eddyhhlure1Eddy/ode-ComfyUI-WanVideoWrapper)
- ODEv2 by eddyhhlure1Eddy: [I-Ching-Informed Adaptive ODE Scheduler](https://github.com/eddyhhlure1Eddy/I-Ching-Informed-Adaptive-ODE-Scheduler), [doi:10.5281/zenodo.17445974](https://doi.org/10.5281/zenodo.17445974)
- SA-ODE by eddyhhlure1Eddy, also included in kijai's [ComfyUI-WanVideoWrapper](https://github.com/kijai/ComfyUI-WanVideoWrapper) as [`FlowMatchSAODEStableScheduler`](https://github.com/kijai/ComfyUI-WanVideoWrapper/blob/main/wanvideo/schedulers/fm_sa_ode.py)
