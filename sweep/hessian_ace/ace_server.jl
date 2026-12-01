# ace_server.jl : persistent evaluator for a fitted linear ACE correction (stdin/stdout protocol).
# usage: julia -t N ace_server.jl model.json   (model.json: {"spec":..., "coeffs":[...], "Z":[...]})
# request : one line "ef" or "efh <h>" followed by one line of 3N space-separated coords (A)
# reply   : "E <e> F <3N numbers> [H <n3^2 numbers>]"   (eV, eV/A, eV/A^2 ; H = central difference)
include(joinpath(@__DIR__, "ace_basis.jl"))
spec = JSON.parsefile(ARGS[1])
Z = Int.(spec["Z"]); model = build(spec["spec"])
ACEpotentials.Models.set_parameters!(model, Float64.(spec["coeffs"]))   # linear parameters [WB; Wpair]
mdl = model.model; const RC = Float64(ustrip(M.cutoff_radius(model)))
using ACEpotentials.Models: evaluate_ed
const CO = Float64.(spec["coeffs"])
const ORDER1 = Int(spec["spec"]["order"]) == 1      # ACEpotentials 0.10.3 evaluate_ed fails for order 1; use the basis route
function ef(X)
    if ORDER1
        e, F = basis_ef(model, Z, X)
        return dot(e, CO), F * CO
    end
    n = size(X, 2); E = 0.0; F = zeros(3, n)
    for i in 1:n
        js = [j for j in 1:n if j != i && norm(X[:, j] - X[:, i]) < RC]
        Rs = [SVector{3}(X[:, j] - X[:, i]) for j in js]; Zs = [Z[j] for j in js]
        v, dv = evaluate_ed(mdl, Rs, Zs, Z[i], model.ps, model.st)
        E += v
        for (a, j) in enumerate(js), c in 1:3
            F[c, j] -= dv[a][c]; F[c, i] += dv[a][c]
        end
    end
    return E, vec(F)
end
println("READY"); flush(stdout)
while !eof(stdin)
    cmd = split(readline(stdin)); isempty(cmd) && continue
    X = reshape(parse.(Float64, split(readline(stdin))), 3, :)
    e, f = ef(X)
    print("E ", repr(e), " F ", join(repr.(f), " "))
    if cmd[1] == "efh"
        h = parse(Float64, cmd[2]); n3 = length(X); H = zeros(n3, n3)
        Threads.@threads for a in 1:n3
            Xp = copy(X); Xp[a] += h; Xm = copy(X); Xm[a] -= h
            H[a, :] = -(ef(Xp)[2] .- ef(Xm)[2]) ./ (2h)
        end
        H = (H .+ H') ./ 2
        print(" H ", join(repr.(vec(H)), " "))
    end
    println(); flush(stdout)
end
