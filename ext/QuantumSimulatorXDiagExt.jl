module QuantumSimulatorXDiagExt

using QuantumSimulator,XDiag,SparseArrays,LinearAlgebra

import QuantumSimulator: XD_sector_index, XD_sector_occupations, XD_sector_hopping, XD_sector_sminus, XD_sector_lowering_light,XD_dense, XD_sector_hopping_light

include("XD_sectors.jl")

end #module

