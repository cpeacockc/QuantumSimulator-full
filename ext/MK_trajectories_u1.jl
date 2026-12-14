# Functions for performing quantum trajectory simulations using MPSKit.jl

# Convention: the dense code orders one atom's states (excited, ground), so that Z = [1 0; 0 -1] etc.
# MPSKit orders them by charge, (ground, excited). perm = [2,1] converts between the two.

#One atom's space (charge = number of excitations: 0 ground, 1 excited) and perm
_MK_u1_qubit()=(Vect[U1Irrep](0=>1,1=>1),[2,1])

#Product state as an MPS with U(1): excited[n] says whether atom n is excited.
#For example: MK_product_u1([true,false])   →  |e g>     1 excited
function MK_product_u1(excited::AbstractVector{Bool})
    V,perm=_MK_u1_qubit()
    N=length(excited)
    #one atom's two states, in the dense convention (excited, ground)
    excited_state=ComplexF64[1,0]
    ground_state=ComplexF64[0,1]

    #1. COUNT: n_left[n] excited atoms to the left of atom n (n_left[1] = 0, n_left[N+1] = the total)
    n_left=vcat(0,cumsum(Int.(excited)))

    As=[] #Will collect one tensor A per atom, to be made into a FiniteMPS at the end
    for n in 1:1:N
        #2. STATE: A[left bond, atom, right bond]; a product state needs only one state on each bond
        if excited[n]
            atom_state=excited_state
        else
            atom_state=ground_state
        end
        A=reshape(atom_state[perm],1,2,1)

        #3. BONDS: each bond's charge is the number of excited atoms to its left
        left=Vect[U1Irrep](n_left[n]=>1)
        right=Vect[U1Irrep](n_left[n+1]=>1)

        #4. WRAP: the array as a U(1)-symmetric tensor
        push!(As,TensorMap(A,left⊗V←right))
    end
    return FiniteMPS(identity.(As)) #identity.() turns Vector{Any} into a typed vector
end

#The Néel state as an MPS with U(1): odd atoms excited, even atoms ground (as the dense Product_state(N,"Neel"))
MK_u1_Neel(N::Integer)=MK_product_u1([isodd(n) for n in 1:1:N])

#The Dicke state |S = N/2, M = k − N/2> as a U(1) MPS: (S-)^(N−k) on the fully excited state, normalized, with S- = Σ_n σ-_n.
#A bond holds one state per number of excitations to its left, so it never exceeds k + 1 states and each compression is exact. Returns a normalized FiniteMPS.
function MK_dicke_u1(N::Integer,k::Integer;trunc=trunctol(;rtol=1e-12))
    #START: every atom excited
    ψ=MK_product_u1(trues(N))
    #LOWER N − k times with S-, compressing (SVD, dropping only singular values below trunc) and normalizing after each, so the norm never grows like a factorial
    S_minus=MK_lowering_u1(ones(N),N)
    for _ in 1:1:N-k
        ψ=changebonds!(S_minus*ψ,SvdCut(;trunc=trunc);normalize=true)
    end
    return ψ
end

#A random normalised MPS of N atoms with k excited, U(1)-symmetric, with about χ states per bond
function MK_u1_random_psi(N::Integer,k::Integer,χ::Integer;rng::AbstractRNG=Random.default_rng())
    V,_=_MK_u1_qubit()

    #1. BONDS: a bond's charge is the number of excited atoms to its left, anything from 0 to k
    #χ is shared equally between the k+1 charges (÷ is integer division), at least 1 state each
    states_per_charge=max(1,χ÷(k+1))
    #the ... passes the list's entries as separate arguments
    bond=Vect[U1Irrep]([q=>states_per_charge for q in 0:1:k]...)
    #the ends: no excitations to the left of the chain, all k to the left of its right end
    left_end=Vect[U1Irrep](0=>1)
    right_end=Vect[U1Irrep](k=>1)

    #2. FILL: every tensor with random numbers drawn from rng
    random_tensor(T,space)=rand(rng,T,space)
    ψ=FiniteMPS(random_tensor,ComplexF64,fill(V,N),bond;left=left_end,right=right_end)

    #3. NORMALIZE
    return normalize!(ψ)
end

#Σ_nm C[n,m] σ+_n σ-_m with U(1) as MPSKit's FiniteMPOHamiltonian
function MK_pm_hamiltonian_u1(C::AbstractMatrix,N::Integer)
    V,perm=_MK_u1_qubit()
    S_p=ComplexF64[0 1;0 0][perm,perm] #σ+
    S_m=ComplexF64[0 0;1 0][perm,perm] #σ-

    #1. OPERATORS
    #hop = σ+ on the first atom ⊗ σ- on the second, as an array hop[out1,out2,in1,in2]
    hop_array=ComplexF64[S_p[out1,in1]*S_m[out2,in2] for out1 in 1:2, out2 in 1:2, in1 in 1:2, in2 in 1:2]
    hop=TensorMap(hop_array,V⊗V←V⊗V)
    #population = σ+σ-, the projector on one atom's excited state
    population=TensorMap(S_p*S_m,V←V)

    #2. TERMS: each is (where it acts) => (coefficient × operator); zero coefficients are skipped
    terms=[]
    #n ≠ m: C[n,m] σ+_n σ-_m moves an excitation from atom m to atom n
    for n in 1:1:N
        for m in 1:1:N
            if n!=m && C[n,m]!=0
                push!(terms,(n,m)=>C[n,m]*hop)
            end
        end
    end
    #n = m: C[n,n] × the excited population of atom n
    for n in 1:1:N
        if C[n,n]!=0
            push!(terms,n=>C[n,n]*population)
        end
    end

    #3. ASSEMBLE: MPSKit turns the list of terms into an MPO (the ... passes them as separate arguments)
    return FiniteMPOHamiltonian(fill(V,N),terms...)
end

#MK_pm_hamiltonian_u1 as a plain FiniteMPO, compressed. Change rtol to change the compression; trunc=nothing skips it.
function MK_pm_op_u1(C::AbstractMatrix,N::Integer;trunc=trunctol(;rtol=1e-12))
    #1. BUILD
    O=FiniteMPO(MK_pm_hamiltonian_u1(C,N))
    if trunc===nothing
        return O
    end
    #2. COMPRESS: SVD each bond and drop the singular values below trunc
    return changebonds!(O,SvdCut(;trunc=trunc))
end


#One jump channel L = Σ_n c[n] σ-_n as an MPO with U(1) charge −1, written by hand (MPSKit's FiniteMPOHamiltonian takes only charge-conserving terms).
#The bond holds "not lowered yet" (charge 0) and "lowered already" (charge −1); W_s = [1 c[s]σ-; 0 1]. Left edge charge 0, right edge −1: exactly one site lowers.
#=
term        site 1             site 2             site 3
c1 σ-_1     before→after (c1σ-) after→after (1)    after→after (1)
c2 σ-_2     before→before (1)   before→after (c2σ-) after→after (1)
c3 σ-_3     before→before (1)   before→before (1)   before→after (c3σ-)
=#
# The MPO of Σ_s c[s] S⁻_s on N qubits, U(1)-symmetric.
# Each site carries W = [1, c[s] S⁻; 0, 1] in the bond basis (before, after): before = not lowered yet (charge 0), after = lowered already (charge −1).
function MK_lowering_u1(c::AbstractVector,N::Integer)
    V,perm=_MK_u1_qubit() #qubit space
    S_m=ComplexF64[0 0;1 0][perm,perm];I2=Matrix{ComplexF64}(I,2,2) #S- and Id

    #The bond in the bulk, and the one-state bonds at the two ends of the chain
    bond=Vect[U1Irrep](0=>1,-1=>1)
    left_end=Vect[U1Irrep](0=>1)    #only "before"
    right_end=Vect[U1Irrep](-1=>1)  #only "after"
    #Where "before" and "after" sit in the bond (TensorKit's order)
    charges=[sector.charge for sector in sectors(bond)]
    before=findfirst(==(0),charges)
    after=findfirst(==(-1),charges)

    Ws=[] #Will collect one tensor W per site, to be made into a FiniteMPO at the end
    for s in 1:1:N
        #1. BULK: W[left bond, qubit out, qubit in, right bond]
        W=zeros(ComplexF64,dim(bond),2,2,dim(bond))
        W[before,:,:,before]=I2       #not lowered yet, and not here
        W[before,:,:,after]=c[s]*S_m  #lowered here
        W[after,:,:,after]=I2         #lowered already
        left=bond;right=bond

        #2. EDGES: the first site keeps only the row "before", the last site only the column "after"
        if s==1
            W=W[before:before,:,:,:]
            left=left_end
        end
        if s==N
            W=W[:,:,:,after:after]
            right=right_end
        end

        #3. WRAP: the array as a U(1)-symmetric tensor
        push!(Ws,TensorMap(W,left⊗V←V⊗right))
    end
    return FiniteMPO(identity.(Ws)) #identity.() turns Vector{Any} into a typed vector
end

#The no-jump evolution ψ → exp(-i H_eff δ) ψ with the norm left alone: ‖ψ‖² is the survival probability (Daley arXiv:1405.6694v1, Eq. (37)).
#If the largest bond is below χ: two-site TDVP in substeps of at most δ_sub (the bond grows, truncated at χ). Otherwise: one one-site TDVP step (the bond fixed).
#Returns the evolved, unnormalized MPS.
function MK_propagate_switch(psi::FiniteMPS,Heff,δ::Real,χ::Integer;δ_sub::Real=5e-5,tol::Real=1e-12,krylovdim::Integer=30)
    #Arnoldi, not MPSKit's default Lanczos, because H_eff is not Hermitian
    integrator=Arnoldi(;tol=tol,krylovdim=krylovdim,maxiter=100)

    #Check the largest bond inside the chain
    largest_bond=maximum(dim(left_virtualspace(psi,n)) for n in 2:1:length(psi))

    #If below max bond dimension
    if largest_bond<χ
        #Grow bond with two-site TDVP; 
        #While the bond is small, part of H_eff cannot act yet; the error grows with the step length, so cut δ into shorter steps.
        #n_sub equal substeps of at most δ_sub, each truncated to χ states (n_sub = 1 if δ is already ≤ δ_sub)
        n_sub=max(1,ceil(Int,δ/δ_sub))
        δ_step=δ/n_sub
        #Define the two-site TDVP integrator with the Arnoldi exponentiation
        two_site=TDVP2(;integrator=integrator,trunc=truncrank(χ))
        for _ in 1:1:n_sub
            #Run a two-site TDVP step for δ_step, truncating the bond to χ states. 
            #timestep returns (state, environments): [1] keeps only the state. The start time 0.0 does not matter, since H_eff does not depend on time
            psi=timestep(psi,Heff,0.0,δ_step,two_site)[1]
        end
    else
        #After bond hits limit start one-site TDVP
        one_site=TDVP(;integrator=integrator)
        psi=timestep(psi,Heff,0.0,δ,one_site)[1]
    end
    return psi
end

#<ψ|O|ψ> of one observable given as an MPO, ψ normalized (the MPS method of _obs_expect in src/Open_systems.jl).
#O must be Hermitian, so the imaginary part is only rounding; above 1e-10 max(1,|<O>|) it is an error. Returns a real number.
function _obs_expect(psi::FiniteMPS,O::FiniteMPO)
    v=dot(psi,O,psi)
    if abs(imag(v)) >= 1e-10*max(1,abs(v))
        error("Ops observable has imaginary expectation $v -- Ops must be Hermitian")
    end
    return real(v)
end

#One step dt of the waiting-time trajectory on an MPS (Daley, arXiv:1405.6694v1, Eqs. (36)-(39)); the MPS twin of _wait_advance_sectors.
#phi is NOT normalized: S = ‖phi‖² is the survival since the last jump. When S falls to the draw r: a jump, then a new r. L_dag_Ls[c] = L_c†L_c as MPOs.
#Returns the unnormalized state at the step's end and the current draw.
function _MK_wait_advance(phi::FiniteMPS,propagate,L_dag_Ls,Jump_ops,dt::Real,r::Real,rng::AbstractRNG,trunc;tol::Real=1e-6,jumps=Tuple{Float64,Int}[])
    #TRIAL: evolve to the step's end as if no jump comes
    t_left=dt #the time left in the step
    phi_end=propagate(phi,t_left)

    #the survival at the step's end is below the draw: a jump lies inside the time left
    while norm(phi_end)^2<r
        #the jump time and the state at it, normalized (an MPS is divided by multiplying with 1/norm)
        t_jump,psi=_jump_time(phi,propagate,r,t_left,norm(phi_end)^2;tol=tol)
        psi=psi*(1/norm(psi))

        #each channel's rate <ψ|L_c† L_c|ψ>, then one channel drawn with probability ∝ its rate
        rates=[real(dot(psi,L_dag_L,psi)) for L_dag_L in L_dag_Ls]
        c=_jump_channel(rates,rng)

        #record the jump's time since the step's start, and its channel
        t_elapsed=dt-t_left #the part of the step already used
        push!(jumps,(t_elapsed+t_jump,c))

        #JUMP: L_c ψ. Applying the MPO doubles the bond, so compress it back (SvdCut at trunc; normalize=false leaves the norm to the next line)
        phi=changebonds!(Jump_ops[c]*psi,SvdCut(;trunc=trunc);normalize=true) 
        #Already normalized by changebonds

        #RE-INITIALIZE: a new draw, and a new trial over the rest of the step
        r=rand(rng)
        t_left-=t_jump
        phi_end=propagate(phi,t_left)
    end
    return phi_end,r
end

#A quantum trajectory by the waiting-time method on a U(1) MPS; the MPS twin of Jump_TE_sectors.
#Step i runs from t_list[i] − dt to t_list[i]. No-jump evolution by MK_propagate_switch at bond χ; each jump compressed to bond χ, discarded weight ≤ cutoff.
#Returns readout times, observables, the bonds at each readout, and every jump's time and channel.
function MK_Jump_TE(psi_0::FiniteMPS,Heff,Jump_ops,t_list::AbstractVector{<:Real},dt::Real,χ::Integer;
                    cutoff::Real=1e-12,δ_sub::Real=5e-5,krylov_tol::Real=1e-12,t_save_index=eachindex(t_list),Ops::AbstractVector=[],
                    tol::Real=1e-6,rng::AbstractRNG=Random.default_rng(),on_save=nothing)
    #The record. At each readout: its time, the observables, the bonds. At each jump: its time and channel.
    times=Float64[]
    obs_t=Vector{Float64}[]
    bonds_t=Vector{Int}[]
    jump_t=Float64[]
    jump_ch=Int[]
    #Define what to save
    record()=(times=times,obs=obs_t,bonddims=bonds_t,jump_times=jump_t,jump_channels=jump_ch)

    #The no-jump evolution
    propagate(x,δ)=MK_propagate_switch(x,Heff,δ,χ;δ_sub=δ_sub,tol=krylov_tol)
    #each channel's L†L
    L_dag_Ls=[conj(L)*L for L in Jump_ops]
    #bond at most χ, and the dropped singular values together at most sqrt(cutoff) of the total
    trunc=truncrank(χ)&truncerror(;rtol=sqrt(cutoff))

    #Initialize the state and the first draw r
    phi=complex(psi_0)
    r=rand(rng)

    for i in 1:1:length(t_list)
        t_step_start=t_list[i]-dt

        #Evolve one step dt by the waiting-time method
        step_jumps=Tuple{Float64,Int}[]
        phi,r=_MK_wait_advance(phi,propagate,L_dag_Ls,Jump_ops,dt,r,rng,trunc;tol=tol,jumps=step_jumps)

        #Store each jump's time and channel, relative to the step's start
        for (τ,c) in step_jumps
            push!(jump_t,t_step_start+τ)
            push!(jump_ch,c)
        end

        #Readout of the normalized state: every observable, and the bond between each pair of neighbouring atoms
        if i in t_save_index
            psi=phi*(1/norm(phi))
            push!(times,t_list[i])
            push!(obs_t,Float64[_obs_expect(psi,O) for O in Ops])
            push!(bonds_t,[dim(left_virtualspace(psi,n)) for n in 2:1:length(psi)])
            if on_save!==nothing
                on_save(record())
            end
        end
    end
    return record()
end