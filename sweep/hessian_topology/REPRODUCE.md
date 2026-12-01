# Reproduce

```bash
# environment: ../hessian_ace/environment/ENVIRONMENT.md ; copy ../hessian_ace/env.example.sh to env.sh, edit, then:
. ./env.sh && export CACHE=/path/with/space        # feature caches (a few GB)
python p3_data.py                                   # xTB+MACE displacement pools (about 15 min)
python p4_fit.py features && python p4_fit.py reg && python p4_fit.py arms
python topo.py xTB                                  # one potential; TOPO_QUICK=1 forces the quick mode
python run_queue.py 3 topo.py xTB raw_MACE Delta_B_barrier ...
python p6_active.py SA_ace3_none_0 SC_ace3_al1      # after topo.py SA_ace3_none_0
python neb_concerted.py xTB raw_MACE
python p6_coverage.py && python analyze.py && python export_site_data.py
pytest tests ../hessian_ace/tests
```

Order matters only where noted: `p6_active.py` needs the parent's topology result. Base feature caches come from `../hessian_ace/gen_feat.py`.
Each Julia evaluator needs about 2 GB of commit memory; run at most three ACE models at once on a 32 GB machine. On this machine the
system pagefile grew into a nearly full drive when more ran, which killed some Julia processes (see the failure notes in FINDINGS).
