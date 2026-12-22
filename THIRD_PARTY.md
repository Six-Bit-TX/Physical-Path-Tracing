# What we built on

## City, rendering and film

- **[Radiant Foam](https://radfoam.github.io/)** by Shrisudhan Govindarajan, Daniel Rebain, Kwang Moo Yi and Andrea Tagliasacchi established the use of neighboring Voronoi cells for ray traversal in a radiance field. [Power Foam](https://powerfoam.github.io/) extends this approach to bounded power cells. These works informed the optical representation used here.
- Yixuan Li, Lihan Jiang, Linning Xu, Yuanbo Xiangli, Zhenzhi Wang, Dahua Lin and Bo Dai. [MatrixCity, ICCV 2023](https://city-super.github.io/matrixcity/). The authors provide [the Big City source data](https://huggingface.co/datasets/BoDai/MatrixCity) under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Their project acknowledges Unreal Engine 5 City Sample. The dataset's code and the dataset contents have different terms.
- **VastVoro** supplied the Big City full30 checkpoint, directional appearance, mapping to metric coordinates and inspiration for paging. The checkpoint and external implementation stay with the model owners. [Dependency hashes](city/reports/vastvoro.sha256) identify the archived renderer sources.
- **[Road fixture](city/reports/overhead/roads.json).** The [selector](city/overhead_roads.py) projects the occupied metre grid of the fitted MatrixCity Big City export, filters fixed-size street rectangles and keeps their origins and orientations. This compact record also appears under [matched schedules](experiments/matched/roads.json). Keep the MatrixCity attribution above and its [noncommercial terms](https://creativecommons.org/licenses/by-nc/4.0/) with these data.
- **[Return-view regions](evidence/perspective/).** The MatrixCity stress renderer projects the fitted scene with an added ball and shadow. Six RGB8 crops preserve the intact and destructible views at two times. They retain the original sampling and color values. The same MatrixCity credit and noncommercial terms apply.
- **[Power Foam](https://github.com/theialab/powerfoam)** and **[FlashVoro](https://github.com/Six-Bit-TX/FlashVoro)** informed the use of finite supports, power cells and hardware traversal. The city renderer combines support tests with rigid transforms and breakable anchors. FlashVoro's upstream [notice](licenses/FlashVoro-NOTICE.txt) credits Power Foam and records source revisions. Its [Apache 2.0 text](licenses/FlashVoro-LICENSE.txt) is retained for provenance and does not assign a license to this project.
- **[2,048 Giants](assets/CREDITS.md).** The poster and hero shots use one repeated, rotated, reconstructed waterfront. Ball motion and fracture are simulated, with stylized debris appearance and a synthesized stereo soundtrack generated from impact timing. The six chapter titles follow the simulated flight. The film itself is supplied separately.
- **[Figure inputs](city/paper/inputs/).** The fracture panel is a renderer frame from the separate 64 m stress test. The overhead maps, intervention outlines, zooms and fidelity crops are experimental views. The original rendering changes the contrast of the static city and shows reference positions in the intervention sequence. Quantitative errors come from pre-encoding arrays. The schematic and plots are generated from recorded trajectories and measurements.
- **Typography.** Łukasz Dziedzic's Lato and the Liberation Fonts contributors' Liberation Serif are bundled for reproducible graphics. Their [Lato](city/paper/fonts/Lato-LICENSE.txt) and [Liberation](city/paper/fonts/Liberation-LICENSE.txt) notices include the SIL Open Font License 1.1 text.

## Scientific precedents

The research builds on earlier approaches to culling, catch-up, event proxies, backward demand, conservative scheduling and ray traversal. The delayed chain's two sweeps specialize a one-dimensional distance transform. The research question concerns the dependency graph that should be evaluated for a requested observation.

[Prior work, differences, comparisons and sources](references/prior-work.tsv) · [Bibliography](references/references.bib)

- [View-dependent culling of dynamic systems in virtual environments](https://doi.org/10.1145/253284.253307). Foundational graphics precedent for hidden state and catch-up lag.
- [Proxy Simulations for Efficient Dynamics](https://pages.cs.wisc.edu/~schenney/research/culling/eg2001.pdf). Discrete-event proxies for offscreen traffic and agents.
- [View-Dependent Dynamics of Articulated Bodies](https://doi.org/10.1002/cav.245). Adaptive articulated dynamics.
- [View-Dependent Multiscale Fluid Simulation](https://doi.org/10.1109/TVCG.2012.117). Viewer-dependent fluid resolution.
- [Observer-Centric Virtual World Architecture. The Lazy Update World Model](https://github.com/junminglazy/Lazy-Update-World-Model). Independent design note v2.1 on internal and external clocks.
- [Demand Driven Simulation. BACKSIM](https://doi.org/10.1145/37888.37915). Recursive requests through circuit connectivity and time.
- [Demand-driven, concurrent discrete event simulation](https://hdl.handle.net/1842/12973). Conservative interval requests and communication costs in distributed discrete-event simulation.
- [Adapton. Composable, Demand-Driven Incremental Computation](https://doi.org/10.1145/2594291.2594324). Demand evaluation and reuse after input changes.
- [Event-Driven Simulation for Rapid Iterative Development of Distributed Space Flight Software](https://arxiv.org/abs/2505.12502). Lazy propagation of continuous flight dynamics on access.
- [Perfect simulation for interacting point processes, loss networks and Ising models](https://doi.org/10.1016/S0304-4149(02)00180-1). Backward ancestor search followed by forward construction.
- [Distance Transforms of Sampled Functions](https://doi.org/10.4086/toc.2012.v008a019). Algorithm 2 gives the one-dimensional L1 sweeps used in the street schedule after negation and scaling.
- [Virtual Time](https://doi.org/10.1145/3916.3988). Optimistic execution with rollback.
- [Timewarp Rigid Body Simulation](https://doi.org/10.1145/344779.344866). Asynchronous rigid-body clocks with contact rollback.
- [Speculative Parallel Asynchronous Contact Mechanics](https://doi.org/10.1145/2366145.2366170). Certifying collision-free intervals in speculative asynchronous contact integration.
- [Many-Worlds Browsing for Control of Multibody Dynamics](https://graphics.cs.cmu.edu/projects/mwb/manyWorldsBrowsing.pdf#page=6). Motion editing reactivates bodies on changed contacts with stored ghost trajectories.
- [DynamO. A free O(N) general event-driven molecular dynamics simulator](https://doi.org/10.1002/jcc.21915). Delayed-state updates and neighbor lists.
- [Thermalization and Hydrodynamics in an Interacting Integrable System. The Case of Hard Rods](https://doi.org/10.1007/s10955-024-03282-z). Remove excluded length from ordered rod positions.
- [Dynamics of a Simple Many-Body System of Hard Rods](https://doi.org/10.1063/1.1704288). Equal-mass hard-rod mapping to free particle paths.
- [Broad-Phase Collision Detection with CUDA](https://developer.nvidia.com/gpugems/gpugems3/part-v-physics-simulation/chapter-32-broad-phase-collision-detection-cuda). Spatial subdivision on the GPU.
- [Graphical Modeling and Animation of Brittle Fracture](https://doi.org/10.1145/311535.311550). Stress-driven propagation of fractures.
- [PhysGaussian. Physics-Integrated 3D Gaussians for Generative Dynamics](https://doi.org/10.1109/CVPR52733.2024.00420). Common primitives for physics and appearance.
- [Fracture-GS. Dynamic Fracture Simulation with Physics-Integrated Gaussian Splatting](https://proceedings.iclr.cc/paper_files/paper/2026/hash/3346f8d7c518513060e6ba087e0d5b7e-Abstract-Conference.html). Fracture-aware Gaussian rendering with Collision-MPM.
- [Power Diagrams. Properties, Algorithms and Applications](https://doi.org/10.1137/0216006). Power distance for weighted sites.
- [Power Foam. Unifying Real-Time Differentiable Ray Tracing and Rasterization](https://arxiv.org/abs/2604.24994). Bounded power-cell representation and upstream implementation for FlashVoro.
- [FlashVoro. Efficient Training and Inference for Power Foam](https://arxiv.org/abs/2612.10391). External renderer lineage and backend for early experiments.
- [MatrixCity. A Large-Scale City Dataset for City-Scale Neural Rendering and Beyond](https://doi.org/10.1109/ICCV51070.2023.00297). Big City aerial and street data underlie fitted city geometry.
- [Rendering Complex Scenes with Memory-Coherent Ray Tracing](https://doi.org/10.1145/258734.258791). Ray reordering for geometry access.
- [GigaVoxels. Ray-Guided Streaming for Efficient and Detailed Voxel Rendering](https://doi.org/10.1145/1507149.1507152). Ray-guided residency of geometric detail.
- [Synchrony and time-step](https://carla.readthedocs.io/en/latest/adv_synchrony_timestep/). Virtual clocks and synchronous client delivery discussed in the earlier reveal study.
- [Making Time Make Sense in Robotic Simulation](https://faculty.cs.gwu.edu/gparmer/publications/simpar14_tcs.pdf). Scheduling controller execution versus simulator time in prior project discussions.
- [Conservative Parallel Simulation of a Large Number of Processes](https://doi.org/10.1177/003754979907200307). Shortest-path lower bound on influence arrival, section 2.
- [Distributed and Parallel Demand Driven Logic Simulation Algorithms](https://doi.org/10.1155/1994/12503). Prior parallel marking of delayed logic inputs.
- [Retiming Synchronous Circuitry](https://doi.org/10.1007/BF01759032). Difference constraints for static retiming.

## Build and analysis tools

CUDA and OptiX are external NVIDIA tools. FFmpeg, libx264, OpenSSL, Poppler, Python, NumPy, SciPy, Numba, OpenCV, Pillow, psutil, Matplotlib, ReportLab and pypdf remain separate dependencies. The respective upstream terms apply. Install the packages as described in [the reproduction guide](REPRODUCE.md).
