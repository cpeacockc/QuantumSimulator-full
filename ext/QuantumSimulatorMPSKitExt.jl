module QuantumSimulatorMPSKitExt

using QuantumSimulator,MPSKit,TensorKit,LinearAlgebra,Random
using KrylovKit: Arnoldi

import QuantumSimulator: MK_product_u1, MK_pm_hamiltonian_u1, MK_pm_op_u1, MK_u1_random_psi, MK_dense, MK_lowering_u1, MK_propagate_switch, _obs_expect, _jump_time, _jump_channel, _MK_wait_advance,MK_Jump_TE,MK_u1_Neel,QuantumSunH_MK,Sz_site_MK,_MK_mpo_adjoint,Op_Norm, MK_dicke_u1,MK_trunc,L_n,Lanczos
include("MK_trajectories_u1.jl")
include("MK_dense.jl")
include("MK_models.jl")
include("MK_closed.jl")

end #module
