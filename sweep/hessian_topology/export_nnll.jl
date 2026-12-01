# body order / degrees of every ACE basis function: julia export_nnll.jl spec.json out.json
include(joinpath(@__DIR__, "..", "hessian_ace", "ace_basis.jl"))
m = build(JSON.parsefile(ARGS[1])); nn = ACEpotentials.Models._nnll_basis(m.model)
open(ARGS[2], "w") do io; JSON.print(io, [Dict("nu"=>length(bb), "n"=>sum(b.n for b in bb), "l"=>sum(b.l for b in bb)) for bb in nn]); end
println(length(nn))
