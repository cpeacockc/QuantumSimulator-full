module QuantumSimulatorMPSKitExt

using QuantumSimulator,MPSKit,TensorKit,LinearAlgebra

import QuantumSimulator: MK_product_u1, MK_pm_hamiltonian_u1, MK_pm_op_u1
include("MK_trajectories_u1.jl")

end #module
