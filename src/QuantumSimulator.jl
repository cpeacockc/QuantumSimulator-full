module QuantumSimulator

using LinearAlgebra, SparseArrays, Statistics, Random, KrylovKit
#KrylovKit exports a type Lanczos (its algorithm). Our Lanczos (the b_n, src/Lanczos_functions.jl) is a function of its own, declared here
#before any include, so Julia does not read it as a new constructor of KrylovKit's type. Inside the package, KrylovKit's algorithm is KrylovKit.Lanczos.
function Lanczos end
#Load the whole library in dependency order.
#
#   using QuantumSimulator
#
#The individual files can still be included on their own -- each pulls in what it
#needs -- but this is the convenient entry point.
#
#Lanczos_functions comes before Measurements because Measurements uses
#lanczos_bn_inplace!; loading it the other way round includes Lanczos_functions twice.

include("Pauli_generator.jl")    #operators, product states
include("Models.jl")             #Hamiltonians/models
include("Time_evolution.jl")     #Schrodinger / Heisenberg evolution
include("Lanczos_functions.jl")  #Krylov / operator growth
include("Measurements.jl")       #level statistics, spectral functions
include("Optics.jl")             #quantum optics specific models and builders
include("Open_systems.jl")       #open systems (e.g. quantum optics) simulations
include("Lanczos_statistics.jl") #disorder statistics of the b_n, LIOMs

#--- XDiag backend (ext/XD_sectors.jl)
function XD_sector_index end
function XD_sector_occupations end
function XD_sector_hopping end
function XD_sector_sminus end
function XD_sector_lowering_light end
function XD_sector_hopping_light end
function XD_dense end

#--- MPSKit backend (ext/MK_trajectories_u1.jl)
function MK_product_u1 end
function MK_pm_hamiltonian_u1 end
function MK_pm_op_u1 end
function MK_u1_random_psi end
function MK_dense end
function MK_u1_Neel end
function MK_lowering_u1 end
function MK_propagate_switch end
function _MK_wait_advance end
function MK_Jump_TE end
function QuantumSunH_MK end
function Sz_site_MK end
function _MK_mpo_adjoint end
function MK_dicke_u1 end
function MK_trunc end

########## Exports ##########
#Everything defined above is exported, so `using QuantumSimulator` behaves the same way
#`include("Quantum_simulator.jl")` used to. Names starting with _ stay internal.

#include used to drop LinearAlgebra, SparseArrays, Statistics and Random straight into
#Main, and the examples and the README lean on that -- eigen, spdiagm, mean and friends
#are all used unqualified. Passing them straight back out keeps those scripts working.
for m in (LinearAlgebra, SparseArrays, Statistics, Random)
    for n in names(m)
        isdefined(m,n) || continue        #ask the source module, not this one
        Base.isexported(m,n) || continue  #mirror `using`: public-but-unexported names stay put
        getfield(m,n) isa Module && continue
        @eval export $n
    end
end

for n in names(@__MODULE__; all=true)
    s = String(n)
    startswith(s,"#") && continue                       #compiler-generated
    startswith(s,"_") && continue                       #internal helpers
    n in (:QuantumSimulator,:eval,:include) && continue
    isdefined(@__MODULE__,n) || continue
    getfield(@__MODULE__,n) isa Module && continue      #LinearAlgebra, SparseArrays, ...
    @eval export $n
end

end #module
