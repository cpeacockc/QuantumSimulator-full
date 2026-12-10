using Test,QuantumSimulator,XDiag,LinearAlgebra,SparseArrays,Random,MPSKit,TensorKit
@testset "XDiag sectors: XD_sector_index, XD_sector_hopping" begin
    rng=Xoshiro(1)
    #--- by hand: the dictionary between XDiag's states and the dense basis
    @test XD_sector_index(4,2)==[13,11,10,7,6,4]
    for N in 2:1:7
        A=randn(rng,ComplexF64,N,N);dense=Matrix(Two_Level_H(N,A));blocks=XD_sector_hopping(A,N)
        #--- the sectors are a partition of the 2^N states
        @test sort(reduce(vcat,[XD_sector_index(N,k) for k in 0:1:N]))==collect(1:1:2^N)
        for k in 0:1:N
            s=XD_sector_index(N,k)
            @test sort(s)==[i for i in 1:1:2^N if N-count_ones(i-1)==k]
            #--- every block against dense, a random complex A (no symmetry to hide behind)
            @test Matrix(blocks[k+1])≈dense[s,s] atol=1e-12
            #--- the trace identity: each atom is excited in binomial(N-1,k-1) states of sector k
            if k>=1
                @test tr(blocks[k+1])≈binomial(N-1,k-1)*tr(A) atol=1e-10
            end
            #--- nothing connects two sectors
            if k<N
                @test all(iszero,dense[s,XD_sector_index(N,k+1)])
            end
        end
        #--- by hand: all excited is tr(A), nothing excited is 0
        @test blocks[N+1][1,1]≈tr(A)
        @test blocks[1][1,1]==0
        #--- broken control: half the matrix is caught
        s=XD_sector_index(N,1)
        @test maximum(abs.(Matrix(XD_sector_hopping(A./2,N)[2])-dense[s,s]))>0.1*maximum(abs.(A))
    end
    #--- the spectrum: all sectors together are the full spectrum (a real symmetric J)
    N=6;J=J_fs(chain_positions(N,1.0),P_perp,1.0,2π*0.01)
    levels=sort(reduce(vcat,[LinearAlgebra.eigvals(Hermitian(Matrix(block))) for block in XD_sector_hopping(J,N)]))
    @test levels≈LinearAlgebra.eigvals(Hermitian(Matrix(Two_Level_H(N,J)))) atol=1e-8
    #--- the physical models with offsets: H_eff and R in every sector
    for pos in (chain_positions(4,1.0),square_positions(2,2,1.0)), P in (P_perp,P_par)
        N=4;Δ=1000.0.*randn(rng,N);J=J_fs(pos,P,1.0,2π*0.01)+Diagonal(Δ);Γ=Γ_fs(pos,P,1.0,2π*0.01)
        Heff=Matrix(Two_Level_H(N,J))-(im/2).*Matrix(Two_Level_H(N,Γ));R=Matrix(Two_Level_H(N,Γ))
        Heff_k=XD_sector_hopping(J-(im/2).*Γ,N);R_k=XD_sector_hopping(Γ,N)
        for k in 0:1:N
            s=XD_sector_index(N,k)
            @test Matrix(Heff_k[k+1])≈Heff[s,s] atol=1e-9
            @test Matrix(R_k[k+1])≈R[s,s] atol=1e-12
        end
        @test real(R_k[N+1][1,1])≈N
    end
end

using Test,QuantumSimulator,MPSKit,TensorKit,LinearAlgebra,Random
#the dense index of a pattern b (true = excited), and all patterns of N atoms
index(b)=1+sum((1-b[s])*2^(s-1) for s in 1:1:length(b))
patterns(N)=[Bool.(digits(i,base=2,pad=N)) for i in 0:1:2^N-1]
@testset "MPSKit with U(1): the product state and Σ C_nm σ+_n σ-_m as an MPO" begin
    rng=Xoshiro(1)
    #--- by hand: the bond charges count the excited atoms to the left
    ψ=MK_product_u1([true,true,false,false])
    @test length(ψ)==4 && norm(ψ)≈1
    @test left_virtualspace(ψ,3)==Vect[U1Irrep](2=>1)
    for N in 2:1:5
        C=randn(rng,ComplexF64,N,N);dense=Matrix(Two_Level_H(N,C));O=MK_pm_op_u1(C,N);O_full=MK_pm_op_u1(C,N;trunc=nothing);O_half=MK_pm_op_u1(C./2,N)
        p=randperm(rng,N);O_perm=MK_pm_op_u1(C[p,p],N);worst_half=0.0
        for a in patterns(N), b in patterns(N)
            if sum(a)!=sum(b);continue;end
            element=dot(MK_product_u1(b),O,MK_product_u1(a))
            #--- every matrix element against dense, a random complex C
            @test element≈dense[index(b),index(a)] atol=1e-10
            #--- compression changes nothing
            @test dot(MK_product_u1(b),O_full,MK_product_u1(a))≈element atol=1e-10
            #--- reordering the atoms: MPS site k holds atom p[k]
            a_nat=falses(N);b_nat=falses(N)
            for k in 1:1:N;a_nat[p[k]]=a[k];b_nat[p[k]]=b[k];end
            @test dot(MK_product_u1(b),O_perm,MK_product_u1(a))≈dense[index(b_nat),index(a_nat)] atol=1e-10
            worst_half=max(worst_half,abs(dot(MK_product_u1(b),O_half,MK_product_u1(a))-dense[index(b),index(a)]))
        end
        #--- broken control: C/2 is caught
        @test worst_half>0.1*maximum(abs.(C))
    end
    #--- by hand: one excitation moved from atom 2 to atom 3 is C[3,2]
    N=4;C=randn(rng,ComplexF64,N,N)
    @test dot(MK_product_u1([true,false,true,false]),MK_pm_op_u1(C,N),MK_product_u1([true,true,false,false]))≈C[3,2] atol=1e-10
    #--- the physical models: R(0) = N, and the Hamiltonian form agrees with the MPO form
    for (N,pos) in ((6,chain_positions(6,1.0)),(9,square_positions(3,3,1.0))), P in (P_perp,P_par)
        J=J_fs(pos,P,1.0,2π*0.01);Γ=Γ_fs(pos,P,1.0,2π*0.01);ψ0=MK_product_u1(trues(N))
        @test real(dot(ψ0,MK_pm_op_u1(Γ,N),ψ0))≈N atol=1e-8
        ψ=MK_product_u1([isodd(n) for n in 1:1:N])
        @test expectation_value(ψ,MK_pm_hamiltonian_u1(J,N))≈dot(ψ,MK_pm_op_u1(J,N),ψ) atol=1e-6
    end
    #--- the order of a square along the MPS
    @test square_order(3,"snake")==[1,2,3,6,5,4,7,8,9]
    for n in 2:1:5, kind in ("rowx","snake")
        p=square_order(n,kind);pos=square_positions(n,n,1.0)
        @test sort(p)==collect(1:1:n^2)
        if kind=="snake"
            @test all(norm(pos[p[k+1]]-pos[p[k]])≈1 for k in 1:1:n^2-1)
        end
        J=J_fs(pos,P_perp,1.0,0.3)
        @test eigvals(Symmetric(J[p,p]))≈eigvals(Symmetric(J)) atol=1e-9
    end
end



@testset "MK_u1_random_psi" begin
    for (N,k,χ) in ((8,3,16),(10,5,32),(6,0,8),(6,6,8))
        ψ=MK_u1_random_psi(N,k,χ;rng=Xoshiro(1))
        n_op=MK_pm_op_u1(Matrix(1.0I,N,N),N)
        bonds=[dim(left_virtualspace(ψ,n)) for n in 1:1:N]
        @test norm(ψ)≈1
        @test real(dot(ψ,n_op,ψ))≈k atol=1e-10
        @test maximum(bonds)<=χ
        #--- the same rng seed gives the same state; another seed another one
        @test abs(dot(ψ,MK_u1_random_psi(N,k,χ;rng=Xoshiro(1))))≈1 atol=1e-12
        if 0<k<N
            @test abs(dot(ψ,MK_u1_random_psi(N,k,χ;rng=Xoshiro(2))))<0.9
            @test maximum(bonds)>1
        end
    end
    #--- the empty and full sectors are the product states
    @test abs(dot(MK_u1_random_psi(6,0,8;rng=Xoshiro(3)),MK_product_u1(falses(6))))≈1 atol=1e-12
    @test abs(dot(MK_u1_random_psi(6,6,8;rng=Xoshiro(3)),MK_product_u1(trues(6))))≈1 atol=1e-12
end


