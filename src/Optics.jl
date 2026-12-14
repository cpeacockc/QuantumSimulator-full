using SparseArrays, LinearAlgebra, Random

#Models.jl is built on top of pauli_expand, so pull it in if it isn't already loaded
isdefined(@__MODULE__, :pauli_expand) || include(joinpath(@__DIR__,"Pauli_generator.jl"))


##### OPTICS MODELS #####

## All-to-all H defined by coupling matrix J_ij ##
function Two_Level_H(N::Integer,J::AbstractMatrix;spinflag::String="pauli")
    Big_Op = spzeros(ComplexF64,2^N,2^N)
    for n in 1:N, m in 1:N
        Big_Op += J[n,m] .* (op_create(N,[("+",n)];flag=spinflag) * op_create(N,[("-",m)];flag=spinflag))
    end
    return Big_Op
end

## Non-Hermitian H_eff ##
function Two_Level_Heff(N::Integer,J::AbstractMatrix,Γ::AbstractMatrix;spinflag::String="pauli")
    Big_Op = spzeros(ComplexF64,2^N,2^N)
    for n in 1:N, m in 1:N
        Big_Op += J[n,m] .* (op_create(N,[("+",n)];flag=spinflag) * op_create(N,[("-",m)];flag=spinflag))
    end

    for n in 1:N, m in 1:N
        Big_Op += -(1im/2)*Γ[n,m] .* (op_create(N,[("+",n)];flag=spinflag) * op_create(N,[("-",m)];flag=spinflag))
    end
    return Big_Op
end


#Code for building common quantum optical systems from Green's functions e.g. a single-mode cavity, ring cavity, waveguide, free space

## single-mode, ring cavity, waveguide ##
#Atoms sit at z_n = n*d and lengths are in units of d, so the argument k below is the phase per site k*d
#(e.g. kd = 2π/3 is passed as k = 2π/3)

#Single-mode cavity dissipative coupling matrices (coherent part J_sm is zero)
Γ_sm(N::Integer,Γ_1d::Real)=fill(Γ_1d,N,N)

#Ring cavity dissipative coupling matrices (coherent part J_rc is zero)
Γ_rc(N::Integer,Γ_1d::Real,k::Real)=[Γ_1d*cos(k*(n-m)) for n in 1:1:N, m in 1:1:N]

#Bidirectional waveguide dissipative and coherent coupling matrices
Γ_bw(N::Integer,Γ_1d::Real,k::Real)=Γ_rc(N,Γ_1d,k)
J_bw(N::Integer,Γ_1d::Real,k::Real)=[n==m ? 0.0 : (Γ_1d/2)*sin(k*abs(n-m)) for n in 1:1:N, m in 1:1:N]

#Single-mode cavity positive (Ep) and negative (Em) frequency electric field operators
Ep_sm(N::Integer,Γ_1d::Real)=1im*(Γ_1d/2).*sum(op_create(N,[("-",n)]) for n in 1:1:N)
Em_sm(N::Integer,Γ_1d::Real)=Ep_sm(N,Γ_1d)'

#Ring cavity positive (Ep) and negative (Em) frequency electric field operators
#dir=:R selects the right-moving mode, dir=:L selects left-moving
Ep_rc(N::Integer,Γ_1d::Real,k::Real;dir::Symbol=:R)=
    1im*(Γ_1d/4).*sum(exp((dir==:R ? -1im : 1im)*k*n).*op_create(N,[("-",n)]) for n in 1:1:N)
Em_rc(N::Integer,Γ_1d::Real,k::Real;dir::Symbol=:R)=Ep_rc(N,Γ_1d,k;dir=dir)'

#Waveguide positive (Ep) and negative (Em) frequency electric field operators
#dir=:R selects the right-moving mode, dir=:L selects left-moving
#The sum runs over all atoms, so this is the output field beyond the right (dir=:R) or left (dir=:L) end of the array,
#with the global phase exp(±im*k*z) dropped. For the field inside the array use Ep_coeffs_bw with part (see below)
Ep_bw(N::Integer,Γ_1d::Real,k::Real;dir::Symbol=:R)=
    1im*(Γ_1d/2).*sum(exp((dir==:R ? -1im : 1im)*k*n).*op_create(N,[("-",n)]) for n in 1:1:N)
Em_bw(N::Integer,Γ_1d::Real,k::Real;dir::Symbol=:R)=Ep_bw(N,Γ_1d,k;dir=dir)'

#The coefficients c_n of E+ = Σ_n c_n σ-_n above
#part restricts the sum. Waveguide field at atom ℓ: dir=:R with part=1:ℓ-1 (atoms to its left), dir=:L with part=ℓ+1:N (atoms to its right)
#These omit the phases exp(im*k*ℓ) (dir=:R) and exp(-im*k*ℓ) (dir=:L): restore them before adding the two directions
Ep_coeffs_sm(N::Integer,Γ_1d::Real)=fill(1im*Γ_1d/2,N)
Ep_coeffs_rc(N::Integer,Γ_1d::Real,k::Real;dir::Symbol=:R,part::AbstractRange=1:N)=[n in part ? 1im*(Γ_1d/4)*exp((dir==:R ? -1im : 1im)*k*n) : 0.0im for n in 1:1:N]
Ep_coeffs_bw(N::Integer,Γ_1d::Real,k::Real;dir::Symbol=:R,part::AbstractRange=1:N)=[n in part ? 1im*(Γ_1d/2)*exp((dir==:R ? -1im : 1im)*k*n) : 0.0im for n in 1:1:N]


## FREE SPACE ##

#Polarizations: P_par in the plane (xy), P_perp perpendicular to xy-plane (z).
const P_par=[1.0,0.0,0.0]
const P_perp=[0.0,0.0,1.0]

#Atom positions as 3-vectors at spacing d: the chain r_n = (n d, 0, 0); the square array r_(a,b) = (a d, b d, 0)
#atom number (b-1)Nx + a sits at (a d, b d, 0)
chain_positions(N::Integer,d::Real)=[[n*d,0.0,0.0] for n in 1:1:N]
square_positions(Nx::Integer,Ny::Integer,d::Real)=[[a*d,b*d,0.0] for b in 1:1:Ny for a in 1:1:Nx]
#The ring of N atoms in the xy-plane, centred at the origin, nearest-neighbour chord d: r_n = ρ (cos 2πn/N, sin 2πn/N, 0), ρ = d/(2 sin(π/N))
ring_positions(N::Integer,d::Real)=[(d/(2*sin(π/N))).*[cos(2π*n/N),sin(2π*n/N),0.0] for n in 1:1:N]

#Lattice-position disorder: every atom moved by independent normally distributed random numbers (mean 0, standard deviation σ)
#σ is an absolute length in the units of pos: for standard deviation σd, pass σ*d
#First input from previous fcts. Set axes to 1:D (spatial dim, defaults to 3D disorder)
displaced_positions(pos::AbstractVector,σ::Real,rng::AbstractRNG;axes=1:3)=[r .+ σ.*[a in axes ? randn(rng) : 0.0 for a in 1:1:3] for r in pos]

#The order of the n×n square's atoms along the MPS: site k holds atom p[k] of square_positions(n,n,d).
#kind: "rowx" (row after row), "snake" (every second row reversed), "rowy" (column after column).
function square_order(n::Integer,kind::String)
    if kind=="rowx"
        return collect(1:1:n^2)
    elseif kind=="snake"
        return [(b-1)*n+(isodd(b) ? a : n+1-a) for b in 1:1:n for a in 1:1:n]
    elseif kind=="rowy"
        return [(b-1)*n+a for a in 1:1:n for b in 1:1:n]
    end
    error("square_order: kind \"$kind\" (rowx, snake, rowy)")
end

#Free-space Green's tensor in 3D space for tightly trapped dipoles/atoms of separation vector r
#For details see arXiv:1703.03382v2 eqn 6
#k_0 = 2pi/λ_0 = ω_0/c is the wavevector
#dist is magnitude of |vec(r)| (separation of atoms)
function G_0(r::AbstractVector,k_0::Real)
    dist=norm(r)
    return exp(1im*k_0*dist)/(4π*k_0^2*dist^3)*((k_0^2*dist^2+1im*k_0*dist-1)*I(3)+(-k_0^2*dist^2-3im*k_0*dist+3)*(r*r')/dist^2)
end

#Coherent couplings from real part of G_0: J = -(μ_0*ω_0^2/ħ)*℘'*Re(G_0)*℘ =-(3πΓ_0/k_0)*P'Re(G_0)*P
#Written in units of Γ_0 = ω_0^3|℘|^2/(3πħϵ_0c^3) so that μ_0 ω_0^2 |℘|^2/ħ = 3π Γ_0/k_0
J_fs(R::AbstractVector,P::AbstractVector,Γ_0::Real,k_0::Real)=[i==j ? 0.0 : -(3π*Γ_0/k_0)*real(P'*real(G_0(R[i]-R[j],k_0))*P) for i in 1:1:length(R), j in 1:1:length(R)]

#Dissipative couplings from imaginary part of G_0: Γ = 2(μ_0*ω_0^2/ħ)*℘'*Im(G_0)*℘ = (6πΓ_0/k_0)*P'Im(G_0)*P
#Γ_ii = Γ_0 (p. 4). As k_0 d -> 0 tends to Γ_sm(N,Γ_0)
Γ_fs(R::AbstractVector,P::AbstractVector,Γ_0::Real,k_0::Real)=[i==j ? Γ_0 : (6π*Γ_0/k_0)*real(P'*imag(G_0(R[i]-R[j],k_0))*P) for i in 1:1:length(R), j in 1:1:length(R)]

#Toy model of the above in the near-field (k_0d<<1) limit with power-law XY coupling, variable power α
#J_ij = A (1 − 3cos²θ_ij)/r_ij^α, θ_ij the angle between R[i] − R[j] and the real unit polarization P; J_ii = 0. 
#At α = 3 and A = 3Γ_0/(4(k_0 d)³), lengths in units of d, it is the 1/r³ term of J_fs.
J_XY(R::AbstractVector,P::AbstractVector,A::Real,α::Real)=[i==j ? 0.0 : A*(1-3*(dot(R[i]-R[j],P)/norm(R[i]-R[j]))^2)/norm(R[i]-R[j])^α for i in 1:1:length(R), j in 1:1:length(R)]

#the Dicke state |S = N/2, M = k − N/2>: equal amplitude on every basis state of sector k
function dicke_state(N,k)
    D=binomial(N,k)
    return fill(1/sqrt(D),D)
end