# Third-party licences

The library's own code is MIT (see [LICENSE](LICENSE)). The network code under
`src/stereo_matching/models/<family>/` is adapted from other projects and keeps
their licences. Each directory holds a copy, and they ship with the package.

| Family | Upstream project | Licence of its code | Commercial use |
|---|---|---|---|
| RAFT-Stereo | [princeton-vl/RAFT-Stereo](https://github.com/princeton-vl/RAFT-Stereo) | MIT | Allowed |
| CREStereo | [megvii-research/CREStereo](https://github.com/megvii-research/CREStereo), via [ibaiGorordo/CREStereo-Pytorch](https://github.com/ibaiGorordo/CREStereo-Pytorch) (parts from RAFT and LoFTR) | Apache-2.0, BSD-3-Clause | Allowed |
| AANet | [haofeixu/aanet](https://github.com/haofeixu/aanet) | Apache-2.0 | Allowed |
| FoundationStereo | [NVlabs/FoundationStereo](https://github.com/NVlabs/FoundationStereo) (includes DINOv2 code, Apache-2.0) | NVIDIA licence | **Not allowed**: research only |
| IGEV-Stereo | [gangweiX/IGEV](https://github.com/gangweiX/IGEV) | MIT | Allowed |
| IGEV++ | [gangweiX/IGEV-plusplus](https://github.com/gangweiX/IGEV-plusplus) | MIT | Allowed |
| S2M2 | [junhong-3dv/s2m2](https://github.com/junhong-3dv/s2m2) | CC BY-NC 4.0 | **Not allowed**: non-commercial only |
| UniMatch | [autonomousvision/unimatch](https://github.com/autonomousvision/unimatch) | MIT | Allowed |
| Lite Any Stereo V2 | [TomTomTommi/LiteAnyStereo](https://github.com/TomTomTommi/LiteAnyStereo) | MIT | Allowed |

**FoundationStereo and S2M2 may not be used commercially**, whether through
this library or otherwise, without permission from their authors.

This table covers code. Checkpoints and the datasets they were trained on can
carry their own terms; check the upstream project before using them. This is a
summary, not legal advice.
