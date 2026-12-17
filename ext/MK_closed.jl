#Misc MPSKit functions for closed systems

#The adjoint O† of a FiniteMPO on plain sites: each site operator is replaced by its adjoint, the bond labels stay.
#Site tensor W[left bond, out, in, right bond]; W†[a,p,q,b] = conj(W[a,q,p,b]). MPSKit 0.14.0 has no adjoint of a FiniteMPO.
function _MK_mpo_adjoint(O::FiniteMPO)
    W_adjoint=[]
    for W in parent(O)
        W_array=convert(Array,W) #indices (left bond, out, in, right bond)
        #SWAP out and in, then CONJUGATE
        W_swapped=permutedims(W_array,(1,3,2,4))
        #WRAP in the same spaces: out and in are both ℂ^2
        push!(W_adjoint,TensorMap(conj.(W_swapped),space(W)))
    end
    return FiniteMPO(identity.(W_adjoint)) #identity.() turns Vector{Any} into a typed vector
end

#The infinite-temperature norm of an operator MPO, ||O|| = sqrt(tr(O† O)/2^N), as the dense Op_Norm.
function Op_Norm(O::FiniteMPO)
    N=length(O)
    #MPSKit's norm(O) = sqrt(|dot(O,O)|), dot the Hilbert-Schmidt product tr(O† O) (MPSKit 0.14.0, operators/abstractmpo.jl:106)
    return norm(O)/sqrt(2^N)
end

#ITensors' maxdim and cutoff as a TensorKit truncation: keep at most maxdim singular values, and drop the smallest ones whose discarded weight Σ s²/Σ s² stays below cutoff.
#cutoff = 0 keeps every value within maxdim (truncrank alone). Both keywords must be given.
function MK_trunc(;maxdim::Integer,cutoff::Real)
    if cutoff>0
        #truncerror's rtol bounds the norm of the dropped values, sqrt(Σ s² dropped) ≤ rtol sqrt(Σ s²): rtol = sqrt(cutoff)
        return truncrank(maxdim)&truncerror(;rtol=sqrt(cutoff))
    end
    return truncrank(maxdim)
end

#The commutator [H,O] of two FiniteMPOs, from the product HO alone; HO is cut to trunc (a TensorKit truncation, e.g. MK_trunc(maxdim=300,cutoff=0.0)).
#O = O_(n-2) of the Lanczos chain: Hermitian for even n, anti-Hermitian for odd n, as the dense L_n.
function L_n(O::FiniteMPO,H::FiniteMPO,n::Integer;trunc)
    #PRODUCT: HO, bond χ_H χ_O, cut to trunc by SVD
    HO=changebonds!(H*O,SvdCut(;trunc=trunc))
    #COMMUTATOR: O† = (-1)^n O, so OH = (-1)^n (HO)† and [H,O] = HO + (-1)^(n+1) (HO)†
    HO_adjoint=_MK_mpo_adjoint(HO)
    return HO+((-1)^(n+1))*HO_adjoint
end


#Append the bond dimensions of O (one per cut between neighbouring sites) to bonds; does nothing when bonds is nothing.
function _MK_record_bonds!(bonds,O::FiniteMPO)
    if bonds===nothing
        return nothing
    end
    bond_dims=[dim(space(W,4)) for W in parent(O)[1:end-1]] #space(W,4): the right bond of site tensor W
    push!(bonds,bond_dims)
end

#Append O = O_n to kept; to overlaps the Hilbert-Schmidt overlaps (O_j|O_n) = tr(O_j† O_n)/2^N, and to overlaps_uncut the overlaps (O_j|A_n)/2^N with A_n the operator
#before its cut (O_n = cut(A_n)/b_n), over every kept O_j of the same parity, j = n mod 2, .., n-2, n (oldest first; the last are ||O_n||^2 and (O_n|A_n)). kept[i] = O_(i-1).
#Together they give the Gram matrix and the Liouvillian in the kept basis for an ex-post reorthogonalization (Dargel et al., arXiv:1203.2523 v3, Sec. IV, Eqs. (17)-(18)).
#Does nothing when both are nothing.
function _MK_record_overlaps!(overlaps,overlaps_uncut,kept,O::FiniteMPO,A::FiniteMPO)
    if overlaps===nothing && overlaps_uncut===nothing
        return nothing
    end
    push!(kept,O)
    N=length(O)
    same_parity=kept[mod1(length(kept),2):2:end] #O_n is kept[n+1]: indices 1, 3, .. for even n; 2, 4, .. for odd n
    if overlaps!==nothing
        push!(overlaps,[dot(O_j,O)/2^N for O_j in same_parity]) #MPSKit's dot(A,B) = tr(A† B), as in Op_Norm
    end
    if overlaps_uncut!==nothing
        push!(overlaps_uncut,[dot(O_j,A)/2^N for O_j in same_parity])
    end
end

#Append the weight the last cut removed from O = O_n = cut(A_n)/||A_n||: 1 - ||O_n||^2 = (sum of the dropped s^2)/||A_n||^2
#The cut of HO inside L_n is not counted. Does nothing when discarded is nothing.
function _MK_record_discarded!(discarded,O::FiniteMPO)
    if discarded===nothing
        return nothing
    end
    push!(discarded,1-Op_Norm(O)^2)
end

#Operator Lanczos coefficients of the probe under H, both FiniteMPOs; each new Krylov operator is cut to trunc (e.g. MK_trunc(maxdim=300,cutoff=0.0)).
#A_n = [H,O_(n-1)] - b_(n-1) O_(n-2), b_n = ||A_n|| before the cut, O_n = cut(A_n)/b_n (arXiv:2510.26920 v4, Eq. (A1); its b_n is our b_(n-1)).
#Returns b = [1, b_1, ..., b_(Nsteps-1)], b[1] = 1 the placeholder b_0 as the dense Lanczos; bonds, if an empty Vector is passed, receives the bond dimensions of every O_n kept.
#overlaps, overlaps_uncut and discarded, if empty Vectors are passed, receive per O_n (O_0 first) its overlaps with the earlier O_j of its parity, those of A_n before its cut
#(_MK_record_overlaps!; every O_n then stays in memory), and the weight its cut removed (_MK_record_discarded!). None changes the b_n.
function Lanczos(Probe::FiniteMPO,H::FiniteMPO,Nsteps::Integer;trunc,bonds::Union{Nothing,Vector}=nothing,on_step=nothing,overlaps::Union{Nothing,Vector}=nothing,overlaps_uncut::Union{Nothing,Vector}=nothing,discarded::Union{Nothing,Vector}=nothing)
    cut=SvdCut(;trunc=trunc)
    kept=[] #every O_n, filled only when overlaps or overlaps_uncut is given
    #START: O_0 the normalized probe; b_1 = ||[H,O_0]||, O_1 = [H,O_0]/b_1
    Probe/=Op_Norm(Probe)
    b=Float64[1]
    O_prev=changebonds(Probe,cut)
    _MK_record_bonds!(bonds,O_prev)
    _MK_record_overlaps!(overlaps,overlaps_uncut,kept,O_prev,Probe)
    _MK_record_discarded!(discarded,O_prev)
    commutator=L_n(O_prev,H,2;trunc=trunc)
    push!(b,Op_Norm(commutator))
    O_now=changebonds(commutator,cut)/b[2]
    _MK_record_bonds!(bonds,O_now)
    _MK_record_overlaps!(overlaps,overlaps_uncut,kept,O_now,commutator)
    _MK_record_discarded!(discarded,O_now)
    #RECURSION: at array index n, O_now = O_(n-2) and O_prev = O_(n-3); A = [H,O_now] - b_(n-2) O_prev is A_(n-1), stored as b[n] = b_(n-1)
    for n in 3:1:Nsteps
        commutator=L_n(O_now,H,n;trunc=trunc)
        b_O_prev=b[n-1]*O_prev
        A=commutator-b_O_prev
        b_new=Op_Norm(A)
        O_next=changebonds(A,cut)/b_new
        _MK_record_bonds!(bonds,O_next)
        _MK_record_overlaps!(overlaps,overlaps_uncut,kept,O_next,A)
        _MK_record_discarded!(discarded,O_next)
        O_prev=O_now
        O_now=O_next
        push!(b,b_new)
        #SAVE: hand the b_n so far to on_step (a function of b, e.g. one writing them to file), so a run stopped early keeps them; the records are filled to this step already
        if on_step!==nothing
            on_step(b)
        end
    end
    return b
end