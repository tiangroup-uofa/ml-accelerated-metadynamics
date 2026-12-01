import phase3_train as p
for n in ["pair","ace_2body","ace_3body","ace_4body"]:
    p.features(n); print(n, flush=True)
