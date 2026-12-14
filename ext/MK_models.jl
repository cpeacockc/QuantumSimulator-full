# Spin models as MPOs with MPSKit, on plain sites ℂ^2 (no symmetry): the quantum sun and its S^z probes.
# Spin up first (state 1 = S^z = +1/2), as in pauli_expand: no perm here, unlike MK_trajectories_u1.jl.
#A FiniteMPOHamiltonian as a plain FiniteMPO, compressed: SVD each bond and drop the singular values below trunc.

function _MK_compress(H::FiniteMPOHamiltonian,trunc)
    #CONVERT: MPSKit stores each site of H as a block tensor (one block per open term); make each one a plain tensor
    W_plain=[convert(TensorMap,W) for W in parent(H)]
    O=FiniteMPO(W_plain)
    #COMPRESS
    return changebonds!(O,SvdCut(;trunc=trunc))
end

#S^z = σ^z/2 on one site of N plain sites ℂ^2, identity elsewhere, as a compressed FiniteMPO (bond 1): the probe of the operator Lanczos.
function Sz_site_MK(site::Integer,N::Integer)
    #TERM: S^z on the one site
    Sz=TensorMap(Float64[0.5 0;0 -0.5],ℂ^2←ℂ^2)
    term=(site,)=>Sz
    #ASSEMBLE and COMPRESS: MPSKit carries bond 2 (S^z not placed yet / placed); the compression leaves bond 1
    H_term=FiniteMPOHamiltonian(fill(ℂ^2,N),term)
    return _MK_compress(H_term,trunctol(;rtol=1e-12))
end

#The quantum sun as a compressed FiniteMPO on core+L plain sites ℂ^2, S = σ/2 (Phys. Rev. Research 6, 023030 (2024), Eq. (1), journal version):
#H = H_GOE/sqrt(2^core+1) on sites 1..core + Σ_j alpha^(u_j) S^x_(n_j) S^x_(core+j) + Σ_j h_j S^z_(core+j).
#Same arguments, draws and site order as the dense QuantumSunH(core,L,alpha;...), so one seed gives one realization in both.
function QuantumSunH_MK(core::Integer,L::Integer,alpha::Real;core_function=GOE,
                        h_L::Union{AbstractVector,Nothing}=nothing,connections::Union{Vector{Int},Nothing}=nothing,
                        u_L::Union{AbstractVector,Nothing}=nothing,seed::Integer=rand(Int),trunc=trunctol(;rtol=1e-12))
    #DRAW what was not passed in, in the dense order (x===nothing ? a : b: draw a only when nothing was passed); the dot is drawn under DOT
    Random.seed!(seed)
    h_L=h_L===nothing ? rand(L) : h_L
    connections=connections===nothing ? [rand(1:core) for _ in 1:1:L] : connections
    u_L=u_L===nothing ? rand(L) : u_L

    #COUPLINGS: fields h_j in [0.5,1.5], exponents u_j in [j-0.2,j+0.2]
    h_j=(1.5-0.5).*h_L.+0.5
    xi=0.2
    u_j=[((j+xi)-(j-xi))*u_L[j]+(j-xi) for j in 1:1:L] #(j+xi)-(j-xi) as the dense code writes it: in floating point it is not exactly 0.4

    #DOT: the GOE matrix as one operator on sites 1..core
    H_dot=core_function(core).*(1/sqrt(2^core+1))
    P=ℂ^2
    dot_space=reduce(⊗,fill(P,core)) #P⊗P⊗...⊗P, core times
    #the 2^core x 2^core matrix as a 2x2x...x2 array (out legs, then in legs); column-major, so site 1 is the fastest index, the trailing bit of pauli_expand
    dot_array=reshape(Matrix{Float64}(H_dot),ntuple(_->2,2core))
    dot_op=TensorMap(dot_array,dot_space←dot_space)

    #TERMS: (sites) => operator; the dot first, then for each outer spin its coupling to the dot and its field
    Sx=TensorMap(Float64[0 0.5;0.5 0],P←P)
    Sz=TensorMap(Float64[0.5 0;0 -0.5],P←P)
    terms=[]
    push!(terms,Tuple(1:1:core)=>dot_op)
    for j in 1:1:L
        coupling=alpha^u_j[j]
        push!(terms,(connections[j],core+j)=>coupling*(Sx⊗Sx))
        push!(terms,(core+j,)=>h_j[j]*Sz)
    end

    #ASSEMBLE and COMPRESS
    H_terms=FiniteMPOHamiltonian(fill(P,core+L),terms...) #the ... passes the terms as separate arguments
    return _MK_compress(H_terms,trunc)
end