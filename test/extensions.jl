using Test,QuantumSimulator,LinearAlgebra,SparseArrays,Random,XDiag,MPSKit,TensorKit
#Every extension function against the dense code: build it, turn it into the dense matrix (XD_dense, MK_dense), compare with the same operator built densely; one broken control each

#--- the dense operators: Σ_nm A[n,m] σ+_n σ-_m and Σ_n c[n] σ-_n
dense_hopping(A,N)=Matrix(Two_Level_H(N,A))
dense_lowering(c,N)=Matrix(sum(c[n]*op_create(N,[("-",n)]) for n in 1:1:N))
N=4;rng=Xoshiro(1)
A=randn(rng,ComplexF64,N,N) #random and complex, so no symmetry hides a wrong index
c=randn(rng,ComplexF64,N)

#=============== XDiag ===============#
@testset "XD_sector_index" begin
    @test XD_sector_index(4,2)==[13,11,10,7,6,4] #by hand
    @test sort(reduce(vcat,[XD_sector_index(N,k) for k in 0:1:N]))==collect(1:1:2^N) #the sectors split the 2^N states
end

@testset "XD_sector_occupations" begin
    occupation=XD_sector_occupations(N);Δ=randn(Xoshiro(2),N)
    blocks=[Diagonal(occupation[k+1]*Δ) for k in 0:1:N] #Σ_n Δ_n σ+_n σ-_n, sector by sector
    @test XD_dense(blocks,N)≈dense_hopping(Matrix(Diagonal(Δ)),N) atol=1e-12
    @test !isapprox(XD_dense(blocks,N),dense_hopping(Matrix(Diagonal(reverse(Δ))),N);atol=1e-3) #broken control: atoms reversed
end

@testset "XD_sector_hopping, XD_dense" begin
    @test XD_dense(XD_sector_hopping(A,N),N)≈dense_hopping(A,N) atol=1e-12
    @test !isapprox(XD_dense(XD_sector_hopping(transpose(A),N),N),dense_hopping(A,N);atol=1e-3) #broken control: n and m swapped
end

@testset "XD_sector_sminus" begin
    Sm=XD_sector_sminus(N)
    for n in 1:1:N
        blocks=[k==0 ? nothing : Sm[k+1][n] for k in 0:1:N]
        @test XD_dense(blocks,N;q=-1)≈dense_lowering(Float64.((1:1:N).==n),N) atol=1e-12
    end
    blocks_1=[k==0 ? nothing : Sm[k+1][1] for k in 0:1:N]
    @test !isapprox(XD_dense(blocks_1,N;q=-1),dense_lowering(Float64.((1:1:N).==2),N);atol=1e-3) #broken control: atom 1 is not atom 2
end

@testset "XD_sector_lowering_light" begin
    Sm=XD_sector_sminus(N)
    @test XD_dense(XD_sector_lowering_light(c,Sm),N;q=-1)≈dense_lowering(c,N) atol=1e-12
    @test !isapprox(XD_dense(XD_sector_lowering_light(reverse(c),Sm),N;q=-1),dense_lowering(c,N);atol=1e-3) #broken control: atoms reversed
end

@testset "XD_sector_hopping_light" begin
    Sm=XD_sector_sminus(N)
    @test XD_dense(XD_sector_hopping_light(A,Sm),N)≈dense_hopping(A,N) atol=1e-12
    @test !isapprox(XD_dense(XD_sector_hopping_light(transpose(A),Sm),N),dense_hopping(A,N);atol=1e-3) #broken control
end

#=============== MPSKit ===============#
@testset "MK_product_u1, MK_dense" begin
    #by hand: |e e g g> is the dense unit vector at 1 + 4 + 8 = 13 (site 1 least significant, excited = 0)
    e=zeros(ComplexF64,2^N);e[13]=1
    @test MK_dense(MK_product_u1([true,true,false,false]))≈e atol=1e-12
    @test !isapprox(MK_dense(MK_product_u1([false,false,true,true])),e;atol=1e-3) #broken control: sites reversed
end

@testset "MK_pm_hamiltonian_u1, MK_pm_op_u1" begin
    @test MK_dense(FiniteMPO(MK_pm_hamiltonian_u1(A,N)))≈dense_hopping(A,N) atol=1e-10
    @test MK_dense(MK_pm_op_u1(A,N))≈dense_hopping(A,N) atol=1e-10
    @test !isapprox(MK_dense(MK_pm_op_u1(transpose(A),N)),dense_hopping(A,N);atol=1e-3) #broken control
end

@testset "MK_u1_random_psi" begin
    k=2;χ=4
    ψ=MK_u1_random_psi(N,k,χ;rng=Xoshiro(1));v=MK_dense(ψ)
    sector=[i for i in 1:1:2^N if N-count_ones(i-1)==k] #the dense states with k excited
    @test norm(v)≈1 atol=1e-12
    @test norm(v[sector])≈1 atol=1e-12 #all weight in sector k
    @test maximum(TensorKit.dim(left_virtualspace(ψ,n)) for n in 1:1:N)<=χ
    @test MK_dense(MK_u1_random_psi(N,k,χ;rng=Xoshiro(1)))≈v atol=1e-12 #same seed, same state
    @test abs(dot(MK_dense(MK_u1_random_psi(N,k,χ;rng=Xoshiro(2))),v))<0.9 #broken control: another seed
end

@testset "MK_lowering_u1" begin
    @test MK_dense(MK_lowering_u1(c,N))≈dense_lowering(c,N) atol=1e-12
    @test !isapprox(MK_dense(MK_lowering_u1(reverse(c),N)),dense_lowering(c,N);atol=1e-3) #broken control
end

@testset "MK_dicke_u1" begin
    k=2
    #by hand: equal amplitude on every dense state with k excited (the dense code stores excited as bit 0, so N − count_ones(i − 1) atoms are excited)
    dicke=zeros(ComplexF64,2^N)
    for i in 1:1:2^N
        if N-count_ones(i-1)==k
            dicke[i]=1/sqrt(binomial(N,k))
        end
    end
    ψ=MK_dicke_u1(N,k)
    @test MK_dense(ψ)≈dicke atol=1e-12
    @test maximum(TensorKit.dim(left_virtualspace(ψ,n)) for n in 1:1:N)<=k+1 #one state per excitation number to the left
    @test !isapprox(MK_dense(MK_dicke_u1(N,k-1)),dicke;atol=1e-3) #broken control: one excitation fewer
end

@testset "MK_propagate_switch" begin
    #H_eff = J − (i/2)Γ with J Hermitian and Γ positive semidefinite, random
    J=randn(rng,ComplexF64,N,N);J=(J+J')/2
    B=randn(rng,ComplexF64,N,N);Γ=B*B'/N
    Heff=MK_pm_op_u1(J-(im/2)*Γ,N)
    Heff_dense=dense_hopping(J-(im/2)*Γ,N)
    δ=0.05

    #GROW: from the product state |e e g g> (bond 1); χ = 16 holds any 4-atom state. Error measured 7.0e-5, linear in δ_sub
    ψ=MK_product_u1([true,true,false,false])
    exact=exp(-im*δ*Heff_dense)*MK_dense(ψ)
    @test MK_dense(MK_propagate_switch(ψ,Heff,δ,16;δ_sub=1e-4))≈exact atol=2e-4
    @test !isapprox(MK_dense(MK_propagate_switch(ψ,Heff,2δ,16;δ_sub=1e-4)),exact;atol=1e-3) #broken control: twice the time

    #KEEP: a random state with full bonds (2, 4, 2); χ = its largest bond, so one-site TDVP, exact at full bond (measured 4.8e-16)
    ψ=MK_u1_random_psi(N,2,16;rng=Xoshiro(3))
    χ_full=maximum(TensorKit.dim(left_virtualspace(ψ,n)) for n in 2:1:N)
    exact=exp(-im*δ*Heff_dense)*MK_dense(ψ)
    @test MK_dense(MK_propagate_switch(ψ,Heff,δ,χ_full))≈exact atol=1e-10
    @test !isapprox(MK_dense(MK_propagate_switch(ψ,Heff,2δ,χ_full)),exact;atol=1e-3) #broken control: twice the time
end

@testset "_obs_expect, the MPS method" begin
    ψ=MK_u1_random_psi(N,2,16;rng=Xoshiro(5));v=MK_dense(ψ)
    H=(A+A')/2 #Hermitian
    @test QuantumSimulator._obs_expect(ψ,MK_pm_op_u1(H,N))≈real(v'*dense_hopping(H,N)*v) atol=1e-12
    @test_throws ErrorException QuantumSimulator._obs_expect(ψ,MK_pm_op_u1(A,N)) #broken control: a non-Hermitian O is refused
end

@testset "_MK_wait_advance against the sector route" begin
    #one model on 4 atoms: J Hermitian, Γ positive semidefinite; the channels from the eigenvectors of Γ (as decay_channels)
    J=(A+A')/2
    B=randn(Xoshiro(11),ComplexF64,N,N);Γ=B*B'/N
    F=eigen(Hermitian(Γ))
    channels=[sqrt(F.values[i]).*conj.(F.vectors[:,i]) for i in 1:1:N if F.values[i]>1e-12]
    dt=1.0

    #MPS route: χ = 4 is the full bond at N = 4
    Jump_ops=[MK_lowering_u1(ch,N) for ch in channels]
    L_dag_Ls=[conj(L)*L for L in Jump_ops]
    Heff=MK_pm_op_u1(J-(im/2)*Γ,N)
    propagate(ψ,δ)=MK_propagate_switch(ψ,Heff,δ,4;δ_sub=1e-3)
    function mps_step(seed)
        rng_seed=Xoshiro(seed);jumps=Tuple{Float64,Int}[]
        phi,_=QuantumSimulator._MK_wait_advance(MK_product_u1(trues(N)),propagate,L_dag_Ls,Jump_ops,dt,rand(rng_seed),rng_seed,truncrank(4);jumps=jumps)
        return phi,jumps
    end
    phi_mps,jumps_mps=mps_step(1)

    #sector route, the same seed
    Sm=XD_sector_sminus(N)
    Heff_k=[x->H*x for H in XD_sector_hopping(J-(im/2)*Γ,N)]
    lowering=[XD_sector_lowering_light(ch,Sm) for ch in channels]
    jumps_k=[[L[k+1] for L in lowering] for k in 0:1:N]
    rng_xd=Xoshiro(1);jumps_xd=Tuple{Float64,Int}[]
    phi_xd,k,_=QuantumSimulator._wait_advance_sectors([1.0+0im],N,Heff_k,jumps_k,dt,rand(rng_xd),rng_xd;jumps=jumps_xd)
    v_xd=zeros(ComplexF64,2^N);v_xd[XD_sector_index(N,k)]=phi_xd #sector k placed in the dense basis

    #seed 1 has 4 jumps; the same channels, times and end state (measured to 4e-14)
    @test length(jumps_mps)==4
    @test [ch for (t,ch) in jumps_mps]==[ch for (t,ch) in jumps_xd]
    @test maximum(abs(a[1]-b[1]) for (a,b) in zip(jumps_mps,jumps_xd))<1e-10
    @test MK_dense(phi_mps)≈v_xd atol=1e-10
    #broken control: another seed gives another record
    @test mps_step(3)[2]!=jumps_xd
end
@testset "MK_Jump_TE against Jump_TE_sectors" begin
    #the model of the _MK_wait_advance test; readouts every 0.1 up to t = 1
    J=(A+A')/2
    B=randn(Xoshiro(11),ComplexF64,N,N);Γ=B*B'/N
    F=eigen(Hermitian(Γ))
    channels=[sqrt(F.values[i]).*conj.(F.vectors[:,i]) for i in 1:1:N if F.values[i]>1e-12]
    dt=0.1;t_list=collect(dt:dt:1.0)

    #MPS route, χ = 4 (the full bond at N = 4), observable R = Σ Γ_nm σ+_n σ-_m
    Jump_ops=[MK_lowering_u1(ch,N) for ch in channels]
    mps=MK_Jump_TE(MK_product_u1(trues(N)),MK_pm_op_u1(J-(im/2)*Γ,N),Jump_ops,t_list,dt,4;δ_sub=1e-3,Ops=[MK_pm_op_u1(Γ,N)],rng=Xoshiro(3))

    #sector route, the same seed
    Sm=XD_sector_sminus(N)
    Heff_k=[x->H*x for H in XD_sector_hopping(J-(im/2)*Γ,N)]
    lowering=[XD_sector_lowering_light(ch,Sm) for ch in channels]
    jumps_k=[[L[k+1] for L in lowering] for k in 0:1:N]
    run_sectors(seed)=Jump_TE_sectors([1.0+0im],N,Heff_k,jumps_k,t_list,dt;Ops=[XD_sector_hopping_light(Γ,Sm)],rng=Xoshiro(seed))
    xd=run_sectors(3)

    #seed 3 has 4 jumps; the same channels, jump times and R(t) (measured to 2e-14)
    @test length(mps.jump_times)==4
    @test mps.jump_channels==xd.jump_channels
    @test maximum(abs.(mps.jump_times-xd.jump_times))<1e-10
    @test maximum(abs.([o[1] for o in mps.obs]-[o[1] for o in xd.obs]))<1e-10
    #broken control: another seed's trajectory
    @test mps.jump_times!=run_sectors(1).jump_times
end


#=============== MPSKit, closed systems (ext/MK_models.jl, ext/MK_closed.jl) ===============#
#MK_dense reads each site excited first (perm = [2,1]); on the plain spin-up-first sites of MK_models.jl that flips every spin,
#which turns basis index b into 2^N-1-b: undone by reading the matrix backwards in both indices
dense_up_first(O)=MK_dense(O)[end:-1:1,end:-1:1]

@testset "QuantumSunH_MK" begin
    for (core,L) in [(3,3),(3,5),(5,3)]
        for alpha in [0.4,0.9]
            @test dense_up_first(QuantumSunH_MK(core,L,alpha;seed=1))≈Matrix(QuantumSunH(core,L,alpha;seed=1)) atol=1e-10
        end
    end
    @test !isapprox(dense_up_first(QuantumSunH_MK(3,5,0.7;seed=1)),Matrix(QuantumSunH(3,5,0.7;seed=2));atol=1e-3) #broken control: the next seed
end

@testset "Sz_site_MK" begin
    N_sun=8
    for site in [1,4,8]
        str=zeros(N_sun);str[site]=3
        @test dense_up_first(Sz_site_MK(site,N_sun))≈Matrix(pauli_expand(str,"spin")) atol=1e-12
    end
    str=zeros(N_sun);str[5]=3
    @test !isapprox(dense_up_first(Sz_site_MK(4,N_sun)),Matrix(pauli_expand(str,"spin"));atol=1e-3) #broken control: the neighbouring site
end

@testset "_MK_mpo_adjoint, Op_Norm" begin
    #a real, non-Hermitian operator: H S^z_4, whose adjoint is S^z_4 H
    H_MK=QuantumSunH_MK(3,5,0.7;seed=1);Sz_MK=Sz_site_MK(4,8)
    H_dense=Matrix(QuantumSunH(3,5,0.7;seed=1))
    str=zeros(8);str[4]=3;Sz_dense=Matrix(pauli_expand(str,"spin"))
    HSz_MK=H_MK*Sz_MK
    @test dense_up_first(QuantumSimulator._MK_mpo_adjoint(HSz_MK))≈(H_dense*Sz_dense)' atol=1e-10
    @test !isapprox(dense_up_first(HSz_MK),(H_dense*Sz_dense)';atol=1e-3) #broken control: H S^z is not its own adjoint
    #the norm: by hand ||S^z|| = 1/2; the dense Op_Norm of H
    @test Op_Norm(Sz_MK)≈0.5 atol=1e-12
    @test Op_Norm(H_MK)≈Op_Norm(H_dense) rtol=1e-12
    @test !isapprox(Op_Norm(H_MK),norm(H_dense);rtol=1e-3) #broken control: the norm without 1/sqrt(2^N)
end

@testset "MK_trunc, L_n for MPOs" begin
    #MK_trunc: cutoff 0 is truncrank alone; a cutoff adds truncerror with rtol = sqrt(cutoff)
    @test MK_trunc(maxdim=4,cutoff=0.0)==truncrank(4)
    @test MK_trunc(maxdim=4,cutoff=0.25)==truncrank(4)&truncerror(;rtol=0.5)
    #[H,O] against the dense commutator, uncut: O = S^z_4 (Hermitian, n = 2), then O = [H,S^z_4] (anti-Hermitian, n = 3)
    H_MK=QuantumSunH_MK(3,5,0.7;seed=1);Sz_MK=Sz_site_MK(4,8)
    H_dense=Matrix(QuantumSunH(3,5,0.7;seed=1))
    str=zeros(8);str[4]=3;Sz_dense=Matrix(pauli_expand(str,"spin"))
    LSz_MK=L_n(Sz_MK,H_MK,2;trunc=notrunc())
    LSz_dense=H_dense*Sz_dense-Sz_dense*H_dense
    @test dense_up_first(LSz_MK)≈LSz_dense atol=1e-10
    @test dense_up_first(L_n(LSz_MK,H_MK,3;trunc=notrunc()))≈H_dense*LSz_dense-LSz_dense*H_dense atol=1e-10
    #the production cut with a cap above every bond (8 sites: at most 4^4 = 256) and cutoff 0 drops nothing
    @test dense_up_first(L_n(Sz_MK,H_MK,2;trunc=MK_trunc(maxdim=300,cutoff=0.0)))≈LSz_dense atol=1e-10
    #broken controls: the wrong parity gives the anticommutator HO + OH; a bond of 1 cuts HO
    @test !isapprox(dense_up_first(L_n(Sz_MK,H_MK,3;trunc=notrunc())),LSz_dense;atol=1e-3)
    @test !isapprox(dense_up_first(L_n(Sz_MK,H_MK,2;trunc=MK_trunc(maxdim=1,cutoff=0.0))),LSz_dense;atol=1e-3)
end

@testset "Lanczos for MPOs" begin
    #b_n of S^z_4 against the dense Lanczos, 30 steps at N = 8: uncut, and at the production cap with cutoff 0 (every bond of 8 sites is at most 4^4 = 256)
    H_MK=QuantumSunH_MK(3,5,0.7;seed=1);Sz_MK=Sz_site_MK(4,8)
    H_dense=Matrix(QuantumSunH(3,5,0.7;seed=1))
    str=zeros(8);str[4]=3;Sz_dense=real(Matrix(pauli_expand(str,"spin")))
    b_dense=Lanczos(Sz_dense,H_dense,30)
    @test maximum(abs.(Lanczos(Sz_MK,H_MK,30;trunc=notrunc())-b_dense))<1e-10
    bonds=[]
    @test maximum(abs.(Lanczos(Sz_MK,H_MK,30;trunc=MK_trunc(maxdim=300,cutoff=0.0),bonds=bonds)-b_dense))<1e-10
    #the bond record: O_0 .. O_29, 7 cuts each
    @test length(bonds)==30
    @test all(length.(bonds).==7)
    #broken control: a cap of 4 cuts the Krylov operators
    @test maximum(abs.(Lanczos(Sz_MK,H_MK,30;trunc=MK_trunc(maxdim=4,cutoff=0.0))-b_dense))>1e-3
        #on_step: called after every step with the b_n so far
    lengths=Int[]
    Lanczos(Sz_MK,H_MK,10;trunc=notrunc(),on_step=b->push!(lengths,length(b)))
    @test lengths==collect(3:1:10)
        #overlaps and discarded: the record leaves the b_n bit-equal, uncut (cap 300) and cut (cap 4)
    overlaps=[];discarded=[]
    @test Lanczos(Sz_MK,H_MK,30;trunc=MK_trunc(maxdim=300,cutoff=0.0),overlaps=overlaps,discarded=discarded)==Lanczos(Sz_MK,H_MK,30;trunc=MK_trunc(maxdim=300,cutoff=0.0))
    overlaps_cut=[];discarded_cut=[]
    @test Lanczos(Sz_MK,H_MK,30;trunc=MK_trunc(maxdim=4,cutoff=0.0),overlaps=overlaps_cut,discarded=discarded_cut)==Lanczos(Sz_MK,H_MK,30;trunc=MK_trunc(maxdim=4,cutoff=0.0))
    #uncut: O_0 .. O_29, row n+1 holds (O_j|O_n) for j = n mod 2, .., n (div(n,2)+1 entries); the earlier O_j are orthogonal to O_n, ||O_n||^2 = 1, nothing discarded
    @test length.(overlaps)==[div(n,2)+1 for n in 0:1:29]
    @test maximum(abs(o) for row in overlaps for o in row[1:end-1])<1e-10
    @test maximum(abs(row[end]-1) for row in overlaps)<1e-10
    @test length(discarded)==30
    @test maximum(abs.(discarded))<1e-10
    #cut: the diagonal is 1 minus the discarded weight, which is >= 0 and shows; broken control: the earlier O_j are no longer orthogonal to O_n
    @test maximum(abs(real(overlaps_cut[i][end])-(1-discarded_cut[i])) for i in 1:1:30)<1e-12
    @test minimum(discarded_cut)>-1e-12
    @test maximum(discarded_cut)>1e-3
    @test maximum(abs(o) for row in overlaps_cut for o in row[1:end-1])>1e-3
        #overlaps_uncut, (O_j|A_n) with A_n before its cut: the b_n stay bit-equal; uncut, (O_n|A_n) = b_n (b_0 = 1, the normalized probe) and the earlier O_j are orthogonal to A_n
    overlaps_A=[];overlaps_A_cut=[];overlaps_W_cut=[]
    b_uncut=Lanczos(Sz_MK,H_MK,30;trunc=MK_trunc(maxdim=300,cutoff=0.0),overlaps_uncut=overlaps_A)
    @test b_uncut==Lanczos(Sz_MK,H_MK,30;trunc=MK_trunc(maxdim=300,cutoff=0.0))
    @test length.(overlaps_A)==[div(n,2)+1 for n in 0:1:29]
    @test maximum(abs(overlaps_A[i][end]-b_uncut[i]) for i in 1:1:30)<1e-10
    @test maximum(abs(o) for row in overlaps_A for o in row[1:end-1])<1e-10
    #cut: MPSKit's cut is a projection, so (O_n|A_n) = (cut A_n|A_n)/b_n = b_n ||O_n||^2; broken control: the earlier O_j are no longer orthogonal to A_n
    b_cut=Lanczos(Sz_MK,H_MK,30;trunc=MK_trunc(maxdim=4,cutoff=0.0),overlaps=overlaps_W_cut,overlaps_uncut=overlaps_A_cut)
    @test b_cut==Lanczos(Sz_MK,H_MK,30;trunc=MK_trunc(maxdim=4,cutoff=0.0))
    @test maximum(abs(overlaps_A_cut[i][end]-b_cut[i]*overlaps_W_cut[i][end]) for i in 1:1:30)<1e-10
    @test maximum(abs(o) for row in overlaps_A_cut for o in row[1:end-1])>1e-3
end