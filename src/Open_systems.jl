#Code for perfoming Open system simulations. Models can be found in Models.jl

#<ψ|O|ψ> of one observable given as a function x -> O x, ψ normalized; O must be Hermitian, so the imaginary part is only rounding
function _obs_expect(psi::AbstractVector,op::Function)
    v=dot(psi,op(psi))
    abs(imag(v)) < 1e-10*max(1,abs(v)) || error("Ops observable has imaginary expectation $v -- Ops must be Hermitian")
    return real(v)
end

#Decides which jump channel occurs randomly given the weights (rates) of each channel and a random number r in [0,1)
function _jump_channel(rates,rng::AbstractRNG)
    threshold=rand(rng)*sum(rates);cumulative=rates[1];j=1
    while cumulative<=threshold && j<length(rates)
        j+=1;cumulative+=rates[j]
    end
    return j
end

# Find the time t_jump inside the step where the survival S(t) = ‖exp(-i H_eff t) phi‖² falls to the draw r, 
# i.e. the zero of f(t) = log(S(t)/r): f > 0 no jump yet, f < 0 past the jump.
# Method: false position (assume exponential decay across the two points) with Illinois steps.
function _jump_time(phi, propagate, r::Real, t_left::Real, norm2_end::Real; tol::Real=1e-6)
    log_survival_ratio(norm2) = log(norm2 / r)                      # f, given S = norm2

    # Current state: f_early > 0 at t_early, f_late < 0 at t_late.
    t_early, f_early = 0.0,    log_survival_ratio(norm(phi)^2)      # start of the step
    t_late,  f_late  = t_left, log_survival_ratio(norm2_end)        # end of the step
    last_moved = "none"                                       # which end moved last: "early", "late", "none"

    local t_guess, φ                                         # the guess and the state e^{−i H_eff t_guess} phi
    for _ in 1:50                                            # 50 chosen high enough to converge
        # 1. GUESS: zero of the line through (t_early, f_early) and (t_late, f_late)
        t_guess = t_early + f_early * (t_late - t_early) / (f_early - f_late)

        # 2. MEASURE: evolve to the guess and see how much norm remains
        φ = propagate(phi, t_guess)
        f_guess = log_survival_ratio(norm(φ)^2)

        # 3. DONE?
        abs(f_guess) < tol && break

        # 4. SHRINK the bracket, 5. ILLINOIS if the same end moves twice running
          if f_guess > 0
            #no jump yet: the guess becomes the early end
            t_early=t_guess;f_early=f_guess
            #Illinois: the early end moved twice running, so the late end is stale; halve its f
            if last_moved=="early"
                f_late/=2
            end
            last_moved="early"
        else
            #past the jump: the guess becomes the late end
            t_late=t_guess;f_late=f_guess
            #Illinois: the late end moved twice running, so the early end is stale; halve its f
            if last_moved=="late"
                f_early/=2
            end
            last_moved="late"
        end
    end
    return t_guess, φ
end

#One readout step dt of Daley's waiting-time trajectory (arXiv:1405.6694v1, Sec. III.D, Eqs. (36)-(39)) in excitation-number sectors. phi evolves under H_eff of its sector k,
#unnormalized: ‖phi‖² is the survival since the last jump. When the survival falls below the draw r: a jump (its time by _jump_time, its channel by _jump_channel),
#phi → L_c phi normalized in sector k−1, a new r. Heff[k+1] and Jump_ops[k+1] (the channels from sector k) are functions x -> A x.
#jumps receives (time since the step's start, channel) per jump; krylov_error the largest KrylovKit total error of a propagation that did not converge (0 if all did)
function _wait_advance_sectors(phi::AbstractVector,k::Integer,Heff::AbstractVector,Jump_ops::AbstractVector,dt::Real,r::Real,rng::AbstractRNG;
                               tol::Real=1e-6,krylovdim::Integer=30,jumps=Tuple{Float64,Int}[],krylov_error=Ref(0.0))
    #x evolved by δ under H_eff of the current sector k (k is read at each call, so it follows the jumps)
    function propagate(x,δ)
        y,info=exponentiate(Heff[k+1],-im*δ,x;ishermitian=false,krylovdim=krylovdim) #Krylov exponentiation From KrylovKit
        if info.converged==0
            krylov_error[]=max(krylov_error[],info.normres)
        end
        return y
    end
    t_left=dt                                               #the time left in the step
    phi_end=propagate(phi,t_left)                           #the state at the step's end if no jump comes
    while norm(phi_end)^2<r
        #Calculate the jump time and the state at that time
        t_1,psi=_jump_time(phi,propagate,r,t_left,norm(phi_end)^2;tol=tol)
        psi=psi/norm(psi)
        #Rates from the jump operators/channels of sector k
        rates=zeros(length(Jump_ops[k+1]))
        for c in 1:1:length(rates)
            L_psi=Jump_ops[k+1][c](psi)
            rates[c]=real(dot(L_psi,L_psi))
        end
        #Jump channels  
        c=_jump_channel(rates,rng)
        push!(jumps,(dt-t_left+t_1,c))
        #the jump: L_c psi, normalized, one excitation fewer
        phi=Jump_ops[k+1][c](psi)
        phi=phi/norm(phi)
        k-=1
        #a new draw, and the rest of the timestep
        r=rand(rng)
        t_left-=t_1 #remove already elapsed t_1
        phi_end=propagate(phi,t_left)
    end
    return phi_end,k,r
end

#A quantum trajectory by the waiting time method separated by sectors.
# Heff[k+1]: H_eff in sector k; Jump_ops[k+1]: the channels from sector k to k−1; Ops[o][k+1]: observable o in sector k; all functions x -> A x.
#psi_0 in sector k_0; steps of dt along t_list, readouts at the step indices t_save_index. Returns the readout times, the observables at each (obs[i][o]), the sector at each,
#every jump's time and channel, and the largest Krylov error. on_save, if given, gets that record after each readout (read only: the trajectory is the same without it)
function Jump_TE_sectors(psi_0::AbstractVector,k_0::Integer,Heff::AbstractVector,Jump_ops::AbstractVector,t_list::AbstractVector{<:Real},dt::Real;
                         t_save_index=eachindex(t_list),Ops::AbstractVector=[],tol::Real=1e-6,rng::AbstractRNG=Random.default_rng(),on_save=nothing)
    #the record: readout times, observables, sectors; every jump's time and channel; the largest Krylov error
    times=Float64[];obs_t=Vector{Float64}[];sector_t=Int[]
    jump_t=Float64[];jump_ch=Int[];krylov_error=Ref(0.0)
    #the start, and the first draw r
    phi=ComplexF64.(copy(psi_0));k=k_0
    r=rand(rng)
    for i in 1:1:length(t_list)
        #step i runs from t_list[i] − dt to t_list[i]
        step_jumps=Tuple{Float64,Int}[]
        phi,k,r=_wait_advance_sectors(phi,k,Heff,Jump_ops,dt,r,rng;tol=tol,jumps=step_jumps,krylov_error=krylov_error)
        for (τ,c) in step_jumps
            push!(jump_t,t_list[i]-dt+τ)
            push!(jump_ch,c)
        end
        #a readout: the normalized state, every observable in its sector
        if i in t_save_index
            psi=phi/norm(phi)
            push!(times,t_list[i]);push!(sector_t,k)
            push!(obs_t,Float64[_obs_expect(psi,op[k+1]) for op in Ops])
            if on_save!==nothing
                on_save((times=times,obs=obs_t,sector=sector_t,jump_times=jump_t,jump_channels=jump_ch,krylov_error=krylov_error[]))
            end
        end
    end
    return (times=times,obs=obs_t,sector=sector_t,jump_times=jump_t,jump_channels=jump_ch,krylov_error=krylov_error[])
end


# One step dt of the waiting-time trajectory (Daley, arXiv:1405.6694v1, Eqs. (36)-(39)).
# phi is NOT normalized: S = ‖phi‖² is the survival since the last jump. When S falls to the draw r: jump, sector k → k−1, new r.
# Returns the unnormalized state at the step's end, its sector, and the current draw.
function _wait_advance_sectors(phi::AbstractVector, k::Integer, Heff::AbstractVector, Jump_ops::AbstractVector, dt::Real, r::Real, rng::AbstractRNG;
                               tol::Real=1e-6, krylovdim::Integer=30, jumps=Tuple{Float64,Int}[], krylov_error=Ref(0.0))
    
    # x evolved with Krylov exponentiation for a time δ under H_eff of the current sector k (k is read at each call, so it follows the jumps)
    function propagate(x, δ)
        y, info = exponentiate(Heff[k+1], -im*δ, x; ishermitian=false, krylovdim=krylovdim)   # Krylov exponentiation from KrylovKit
        if info.converged == 0
            krylov_error[] = max(krylov_error[], info.normres)
        end
        return y
    end

    #TRIAL: evolve to the timestep's end as if no jump comes
    t_left = dt                                              # the time left in the step
    phi_end = propagate(phi, t_left)

    # the survival at the step's end is below the draw: a jump lies inside the time left
    while norm(phi_end)^2 < r
        channels = Jump_ops[k+1]                             # the channels out of the current sector k

        # Calculate the jump time and the state at that time, and normalize it
        t_jump, psi = _jump_time(phi, propagate, r, t_left, norm(phi_end)^2; tol=tol)
        psi = psi / norm(psi)

        #Calculate the updated rates of each channel as ‖L_c psi‖²
        rates = zeros(length(channels))
        for c in 1:eachindex(rates)
            L_psi = channels[c](psi)
            rates[c] = real(dot(L_psi, L_psi))
        end
        #Choose the jump channel randomly according to the rates
        c = _jump_channel(rates, rng)

        #Record the jump's time since the step's start, and its channel
        t_elapsed = dt - t_left                              # the part of the step already used
        push!(jumps, (t_elapsed + t_jump, c))

        #JUMP: L_c psi, normalized
        phi = channels[c](psi)
        phi = phi / norm(phi)
        #reduce excitation number: the sector k → k−1
        k -= 1

        #Re-Initialize: a new draw, and a new trial over the rest of the step
        r = rand(rng)
        t_left -= t_jump
        phi_end = propagate(phi, t_left)
    end
    return phi_end, k, r
end

# A quantum trajectory by the waiting-time method, in excitation-number sectors.
# Heff[k+1], Jump_ops[k+1], Ops[o][k+1]: H_eff, the jump channels, and observable o in sector k, all functions x -> A x.
# Step i runs from t_list[i] − dt to t_list[i]. Returns readout times, observables, sectors, jump times and channels, and the largest Krylov error.
function Jump_TE_sectors(psi_0::AbstractVector, k_0::Integer, Heff::AbstractVector, Jump_ops::AbstractVector, t_list::AbstractVector{<:Real}, dt::Real;
                         t_save_index=eachindex(t_list), Ops::AbstractVector=[], tol::Real=1e-6, rng::AbstractRNG=Random.default_rng(), on_save=nothing)
    # The record. At each readout: its time, the observables, the sector.
    times = Float64[]
    obs_t = Vector{Float64}[]
    sector_t = Int[]
    # At each jump: its time and channel. Over the whole run: the largest Krylov error.
    jump_t = Float64[]
    jump_ch = Int[]
    krylov_error = Ref(0.0)
    # The record as it stands when called
    record() = (times=times, obs=obs_t, sector=sector_t, jump_times=jump_t, jump_channels=jump_ch, krylov_error=krylov_error[])

    # The start: the state, its sector, and the first draw r
    phi = ComplexF64.(copy(psi_0))
    k = k_0
    r = rand(rng)

    for i in 1:length(t_list)
        t_step_start = t_list[i] - dt

        # 1. EVOLVE: one step dt, collecting this step's jumps as (time since the step's start, channel)
        step_jumps = Tuple{Float64,Int}[]
        phi, k, r = _wait_advance_sectors(phi, k, Heff, Jump_ops, dt, r, rng; tol=tol, jumps=step_jumps, krylov_error=krylov_error)

        # 2. JUMPS: store each with its absolute time
        for (τ, c) in step_jumps
            push!(jump_t, t_step_start + τ)
            push!(jump_ch, c)
        end

        # 3. READOUT: the normalized state, every observable in the current sector k
        if i in t_save_index
            psi = phi / norm(phi)
            push!(times, t_list[i])
            push!(sector_t, k)
            push!(obs_t, Float64[_obs_expect(psi, op[k+1]) for op in Ops])
            if on_save !== nothing
                on_save(record())
            end
        end
    end
    return record()
end