# ace_basis.jl : evaluate a linear ACE basis (ACEpotentials.jl) for a list of structures.
# usage: julia -t N ace_basis.jl spec.json structures.npz out.npz
#   spec.json       {"order":2,"totaldegree":8,"rcut":4.0,...}
#   structures.npz  X (ns,nat,3) [A], Z (nat) , hess (0/1)
# out.npz: E (ns,nb), F (ns,3nat,nb), H (ns, nut, nb) [upper triangle], prior (nb)
# Force basis is ACEpotentials' analytic evaluate_basis_ed; H = central difference of it.
using ACEpotentials, AtomsBase, StaticArrays, LinearAlgebra, JSON, NPZ, Unitful
using ACEpotentials.Models: evaluate_basis_ed, evaluate_basis, length_basis
const M = ACEpotentials.Models

function build(spec)
    return ace1_model(elements=[:C, :H], order=Int(spec["order"]), totaldegree=spec["totaldegree"] isa Vector ? Float64.(spec["totaldegree"]) : Float64(spec["totaldegree"]),
        rcut=Float64(spec["rcut"]))
end

# open (non-periodic) molecule: neighbour lists built by hand (16 atoms)
function basis_ef(model, Z, X)                      # X :: Matrix 3 x n (A)
    mdl = model.model; ps = model.ps; st = model.st
    n = size(X, 2); rc = Float64(ustrip(M.cutoff_radius(model)))
    nb = length_basis(mdl)
    E = zeros(nb); F = zeros(3n, nb)
    for i in 1:n
        js = [j for j in 1:n if j != i && norm(X[:, j] - X[:, i]) < rc]
        Rs = [SVector{3}(X[:, j] - X[:, i]) for j in js]
        Zs = [Int(Z[j]) for j in js]
        z0 = Int(Z[i])
        v, dv = evaluate_basis_ed(mdl, Rs, Zs, z0, ps, st)
        E .+= v
        for (a, j) in enumerate(js), k in 1:nb
            for c in 1:3
                F[3(j-1)+c, k] -= dv[k, a][c]
                F[3(i-1)+c, k] += dv[k, a][c]
            end
        end
    end
    return E, F
end

function hess_basis(model, Z, X; h=1e-3)
    n = size(X, 2); H = nothing
    for a in 1:3n
        Xp = copy(X); Xp[a] += h; Xm = copy(X); Xm[a] -= h
        _, Fp = basis_ef(model, Z, Xp); _, Fm = basis_ef(model, Z, Xm)
        if H === nothing; H = zeros(3n, 3n, size(Fp, 2)); end
        @views H[a, :, :] .= -(Fp .- Fm) ./ (2h)
    end
    return (H .+ permutedims(H, (2, 1, 3))) ./ 2
end

if abspath(PROGRAM_FILE) == @__FILE__
    spec = JSON.parsefile(ARGS[1]); d = npzread(ARGS[2])
    Xs = d["X"]; Z = Int.(d["Z"]); want = Int(d["hess"][1])
    model = build(spec)
    nb = length_basis(model.model); ns = size(Xs, 1); n = size(Xs, 2)
    @info "ACE basis" spec nb ns n
    nut = n * 3 * (3n + 1) ÷ 2
    E = zeros(ns, nb); F = zeros(ns, 3n, nb); Hc = want == 1 ? zeros(ns, nut, nb) : zeros(1, 1, 1)
    idx = [(i, j) for i in 1:3n for j in i:3n]
    Threads.@threads :dynamic for s in 1:ns
        X = permutedims(Xs[s, :, :])
        e, f = basis_ef(model, Z, X); E[s, :] = e; F[s, :, :] = f
        if want == 1
            H = hess_basis(model, Z, X)
            for (q, (i, j)) in enumerate(idx); Hc[s, q, :] = H[i, j, :]; end
        end
    end
    g = diag(algebraic_smoothness_prior(model; p=4))
    npzwrite(ARGS[3], Dict("E" => E, "F" => F, "H" => Hc, "prior" => collect(g)))
end
