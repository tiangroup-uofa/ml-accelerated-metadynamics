#!/usr/bin/env bash
# GFN2-xTB Hessian + gradient for every geoms/*.xyz, then relaxed R/P endpoints.
# export XTB=/path/to/xtb (6.7.1) and XTBPATH=<xtb>/share/xtb first.
export OMP_NUM_THREADS=2
cd "$(dirname "$0")/geoms"
ls *.xyz | sed 's/.xyz//' | xargs -P 8 -I{} sh -c 'mkdir -p ../xtb/{}; cp {}.xyz ../xtb/{}/in.xyz; cd ../xtb/{}; "$XTB" in.xyz --gfn 2 --hess > hess.log 2>&1; "$XTB" in.xyz --gfn 2 --grad > grad.log 2>&1'
cd ..
for g in R P; do
  mkdir -p xtb_relax/$g; cp xtb/$g/xtbhess.xyz xtb_relax/$g/in.xyz
  (cd xtb_relax/$g; "$XTB" in.xyz --gfn 2 --ohess vtight > o.log 2>&1)
done
