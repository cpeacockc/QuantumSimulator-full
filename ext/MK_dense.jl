#An MPSKit FiniteMPS (plain or U(1)) as the dense vector of the dense code: site 1 the least significant index, each atom excited first (perm).
#Contracts the site tensors as plain arrays, so charged edges (a state with k excitations, a jump MPO) need no special case.
function MK_dense(ψ::FiniteMPS)
    _,perm=_MK_u1_qubit()
    v=ones(ComplexF64,1,1) #(atoms so far, right bond)
    for s in 1:1:length(ψ)
        A=convert(Array,ψ[s])[:,perm,:] #(left bond, atom, right bond)
        D=size(v,1);χl=size(A,1);χr=size(A,3)
        v=reshape(v*reshape(A,χl,2*χr),2*D,χr) #site s more significant than the sites before it
    end
    return v[:,1]
end

#An MPSKit FiniteMPO as the dense matrix of the dense code, same conventions.
function MK_dense(O::FiniteMPO)
    _,perm=_MK_u1_qubit()
    M=ones(ComplexF64,1,1,1) #(out so far, in so far, right bond)
    for s in 1:1:length(O)
        W=convert(Array,convert(TensorMap,O[s]))[:,perm,perm,:] #(left bond, out, in, right bond); a block tensor made plain first
        D=size(M,1);χl=size(W,1);χr=size(W,4)
        M=reshape(reshape(M,D*D,χl)*reshape(W,χl,4*χr),D,D,2,2,χr) #(out, in, out_s, in_s, bond)
        M=reshape(permutedims(M,(1,3,2,4,5)),2*D,2*D,χr)
    end
    return M[:,:,1]
end