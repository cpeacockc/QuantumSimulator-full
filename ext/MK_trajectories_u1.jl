# Functions for performing quantum trajectory simulations using MPSKit.jl

# perm = [2,1] is used everywhere to convert from MPSKit's convention (ground, excited) to dense code convention (excited, ground)
# This is so that Z = [1 0; 0 -1] etc

#One atom's space and its index map
_MK_u1_qubit()=(Vect[U1Irrep](0=>1,1=>1),[2,1])

#Product state, specify number of excited atoms with "true" and their positions. 
#For example: MK_product_u1([true,false])   →  |e g>     1 excited
function MK_product_u1(excited::AbstractVector{Bool})
    V,perm=_MK_u1_qubit();N=length(excited);q=vcat(0,cumsum(Int.(excited)))
    return FiniteMPS([TensorMap(reshape((excited[n] ? ComplexF64[1,0] : ComplexF64[0,1])[perm],1,2,1),Vect[U1Irrep](q[n]=>1)⊗V←Vect[U1Irrep](q[n+1]=>1)) for n in 1:1:N])
end

#The Néel state as an MPS with U(1): odd atoms excited, even atoms ground (as the dense Product_state(N,"Neel"));
MK_u1_Neel(N::Integer)=MK_product_u1([isodd(n) for n in 1:1:N])

#A random normalised MPS of N atoms with k excited (U(1)): MPSKit's FiniteMPS(rand,…)
function MK_u1_random_psi(N::Integer,k::Integer,χ::Integer;rng::AbstractRNG=Random.default_rng())
    V=Vect[U1Irrep](0=>1,1=>1)
    per_charge=max(1,χ÷(k+1))
    bond=Vect[U1Irrep]([q=>per_charge for q in 0:1:k]...)
    ψ=FiniteMPS((T,space)->rand(rng,T,space),ComplexF64,fill(V,N),bond;left=Vect[U1Irrep](0=>1),right=Vect[U1Irrep](k=>1))
    return normalize!(ψ)
end

#Σ_nm C[n,m] σ+_n σ-_m with U(1) as MPSKit's FiniteMPOHamiltonian
function MK_pm_hamiltonian_u1(C::AbstractMatrix,N::Integer)
    V,perm=_MK_u1_qubit();S_p=ComplexF64[0 1;0 0][perm,perm];S_m=ComplexF64[0 0;1 0][perm,perm]
    O_pm=TensorMap(ComplexF64[S_p[o1,i1]*S_m[o2,i2] for o1 in 1:2, o2 in 1:2, i1 in 1:2, i2 in 1:2],V⊗V←V⊗V);O_n=TensorMap(S_p*S_m,V←V)
    terms=vcat([(n,m)=>C[n,m]*O_pm for n in 1:1:N for m in 1:1:N if n!=m && C[n,m]!=0],[n=>C[n,n]*O_n for n in 1:1:N if C[n,n]!=0])
    return FiniteMPOHamiltonian(fill(V,N),terms...)
end

#MK_pm_hamiltonian_u1 as a FiniteMPO compressed by SvdCut at trunc.
#Change rtol to change compression
function MK_pm_op_u1(C::AbstractMatrix,N::Integer;trunc=trunctol(;rtol=1e-12))
    O=FiniteMPO(MK_pm_hamiltonian_u1(C,N))
    if trunc===nothing;return O;end
    return changebonds!(O,SvdCut(;trunc=trunc))
end


