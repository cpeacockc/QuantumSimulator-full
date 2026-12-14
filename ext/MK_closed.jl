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