#The package's basis indices of the states of sector k, in XDiag's order

#Dense code builds tensor product space for two sites as kron(site 2, site 1) 
#XD_sector_index indexes the correct XDiag state (p=Spinhalf(N,k)) to the dense code
#(1-p[s]) turns XDiag's "1 = up" into the dense code's "1 = down" 
XD_sector_index(N::Integer,k::Integer)=[1+sum((1-p[s])*2^(s-1) for s in 1:1:N) for p in Spinhalf(N,k)]

#Which atoms are excited in each state of sector k, in XDiag's order (the order of XD_sector_hopping's blocks): entry k+1 a C(N,k)×N Bool matrix, row a = state a, column n = atom n
#The on-site energies Σ_n Δ_n σ+_n σ-_n in sector k are then the diagonal occupation[k+1]*Δ
function XD_sector_occupations(N::Integer)
    occupation=Vector{Matrix{Bool}}(undef,N+1)
    for k in 0:1:N
        occupation[k+1]=Matrix{Bool}(reduce(vcat,[collect(p)' for p in Spinhalf(N,k)]))
    end
    return occupation
end

#Turn an XDiag operator back to Julia sparse format
function _XD_sparse(ops::OpSum,block::Spinhalf)
    m=coo_matrix(ops,block)
    return sparse(m.row,m.col,ComplexF64.(m.data),m.nrows,m.ncols)
end

#XDiag version of Two_Level_H=Σ_nm A_nm σ+_n σ-_m but sector-by-sector
#WARNING Julia's 1-index means sector k is accessed by [k+1]
function XD_sector_hopping(A::AbstractMatrix,N::Integer)
    ops=OpSum()
    for n in 1:1:N, m in 1:1:N
        if A[n,m]!=0;ops+=ComplexF64(A[n,m])*(Op("S+",n)*Op("S-",m));end
    end
    return [_XD_sparse(ops,Spinhalf(N,k)) for k in 0:1:N]
end

#σ-_n from sector k to sector k−1 for every atom n (XDiag's Spinhalf blocks, k atoms excited): entry k+1 a list of N real sparse matrices with Int32 indices (k = 1, …, N),
#entry 1 empty; N 2^(N−1) nonzeros in all
function XD_sector_sminus(N::Integer)
    Sm=[SparseMatrixCSC{Float64,Int32}[] for k in 0:1:N]
    for k in 1:1:N, n in 1:1:N
        ops=OpSum()
        ops+=1.0*Op("S-",n)
        coo=coo_matrix(ops,Spinhalf(N,k)) #XDiag's coordinate matrix
        #We convert to julia's sparse format.
        push!(Sm[k+1],sparse(Int32.(coo.row),Int32.(coo.col),Float64.(real.(coo.data)),coo.nrows,coo.ncols))
    end
    return Sm
end

#Σ_n c_n σ-_n from sector k to k−1 as a function x -> Σ_n c_n σ-_n x, entry k+1 (k = 1, …, N); the light twin of XD_sector_lowering, Sm from XD_sector_sminus
XD_sector_lowering_light(c::AbstractVector,Sm::AbstractVector)=[k==0 ? (x->zeros(ComplexF64,0)) : (x->_XD_lower_apply(c,Sm[k+1],x)) for k in 0:1:length(Sm)-1]

#Σ_n c_n σ-_n x with the σ-_n of one sector
function _XD_lower_apply(c::AbstractVector,Sm_k::AbstractVector,x::AbstractVector)
    y=zeros(ComplexF64,size(Sm_k[1],1))
    for n in 1:1:length(Sm_k)
        if c[n]!=0
            mul!(y,Sm_k[n],x,c[n],1)
        end
    end
    return y
end


#Σ_nm A_nm σ+_n σ-_m in sector k as a function x -> Σ_n σ+_n Σ_m A_nm σ-_m x, entry k+1 (k = 0, …, N), Sm from XD_sector_sminus; applied from the shared σ-_n, never stored
XD_sector_hopping_light(A::AbstractMatrix,Sm::AbstractVector)=[k==0 ? (x->zeros(ComplexF64,length(x))) : (x->_XD_hop_apply(A,Sm[k+1],x)) for k in 0:1:length(Sm)-1]

#Σ_n σ+_n (Σ_m A_nm σ-_m x) with the σ-_n of one sector: the columns σ-_m x, combined by A, raised back by σ+_n = transpose(σ-_n). Only the atoms m with a nonzero
#column of A are lowered and only the n with a nonzero row raised
function _XD_hop_apply(A::AbstractMatrix,Sm_k::AbstractVector,x::AbstractVector)
    N=length(Sm_k);cols=Int[];rows=Int[]
    #Lower atoms with nonzero m, raise with nonzero n.
    for m in 1:1:N
        if !iszero(view(A,:,m)) #if nonzeros
            push!(cols,m)
        end
        if !iszero(view(A,m,:))
            push!(rows,m)
        end
    end
    lowered=zeros(ComplexF64,size(Sm_k[1],1),length(cols))
    for c in 1:1:length(cols)
        mul!(view(lowered,:,c),Sm_k[cols[c]],x) #Multiply without creating new matrix
    end
    combined=lowered*transpose(A[rows,cols]);y=zeros(ComplexF64,length(x))
    for r in 1:1:length(rows)
        mul!(y,transpose(Sm_k[rows[r]]),view(combined,:,r),1,1)
    end
    return y
end

#Sector blocks as one dense 2^N matrix of the dense code: block k+1 maps sector k to sector k+q (q = 0 for H_eff, R, …; q = −1 for a lowering).
#A block is a matrix, or a function x -> A x (the _light versions), applied to each unit vector of sector k.
function XD_dense(blocks::AbstractVector,N::Integer;q::Integer=0)
    M=zeros(ComplexF64,2^N,2^N)
    for k in 0:1:N
        if k+q<0 || k+q>N;continue;end
        cols=XD_sector_index(N,k);rows=XD_sector_index(N,k+q)
        A=blocks[k+1]
        if A isa Function
            A=hcat([A(ComplexF64.((1:1:length(cols)).==j)) for j in 1:1:length(cols)]...)
        end
        M[rows,cols]=Matrix(A)
    end
    return M
end