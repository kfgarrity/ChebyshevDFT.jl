module Mol

using Printf
using ..Galerkin:gal

#using Trapz
#using Polynomials
#using SpecialPolynomials
#using Base.Threads
#using LinearAlgebra
#using ForwardDiff
#using QuadGK
#using WignerSymbols
#using FastSphericalHarmonics
#using ..Galerkin:get_gal_rep_matrix
#using ..Galerkin:get_gal_rep
#using ..Galerkin:get_gal_rep_matrix_R
#using ..Galerkin:get_rho_gal
#using ..Galerkin:gal_rep_to_rspace
#using ..Galerkin:get_vh_mat
#using ..Galerkin:do_1d_integral
#using ..Galerkin:get_r_grid
#
#using ..Galerkin:MAT_M2N
#using ..Galerkin:MAT_N2M
#
#using ..AngularIntegration:leb
#
#using Plots
#using LoopVectorization
#
include("Atomlist.jl")
#
#using ..UseLibxc:set_functional
##using ..UseLibxc:EXC
##using ..UseLibxc:EXC_sp
##using ..UseLibxc:smooth
##using ..UseLibxc:getVsigma
#
#using Libxc
#
#
#using ..LDA:v_LDA
#using ..LDA:e_LDA
#
#using ..LDA:v_LDA_sp
#using ..LDA:e_LDA_sp
#
#
#
#using ..AngularIntegration:real_gaunt_dict
#using ..AngularIntegration:real_gaunt_arr
#using ..AngularIntegration:makeleb
#using JLD

struct mol_data

    g::Array{gal}
    nat::Float64
    rmax::Array{Float64,1}
    Z::Array{Float64,2}
    types::Array{Symbol}
    coords::Array{Float64,2}
    nspin::Int64
    niters::Int64
    mix::Float64
    mixing_mode::Symbol
    conv_thr::Float64
    nel::Float64
    dq::Float64
    nupdn::Array{Float64}
    exc
    funlist
    gga::Bool
    exx::Float64
    VALS::Array{Float64,2}
    VECTS::Array{Complex{Float64},3}    
    etot::Float64
    e_vxc::Float64
    e_hart::Float64
    e_exx::Float64
    e_ke::Float64
    e_nuc::Float64
    converged::Bool
end

Base.show(io::IO, d::mol_data) = begin

    println(io, "Molecule data: nat=$(d.nat) nel=$(d.nel)  nspin=$(d.nspin)  converged=$(d.converged)")
    println(io)
    for i = 1:$(d.nat)
        coords_str = @printf("%8.6f %8.6f %8.6f\n", d.coords[i,1], d.coords[i,2], d.coords[i,3] )
        println(io, "$(d.types[i])   $(d.Z[i])   $coords_str      rmax $(d.rmax[i]) N M α $(d.g[i].N) $(d.g[i].M) $(d.g[i].α)")
    end
    println(io)    
    
        println(io, "net_charge=$(d.dq)")
    println(io, "conv_thr=$(d.conv_thr) ; niters=$(d.niters)")
    println(io, "Functional: $(d.exc) ; gga=$(d.gga) ; exx=$(d.exx) " )
    println(io)
    if $(d.converged)
        display_energy(d.etot, d.e_vxc, d.e_hart, d.e_exx, d.e_ke, d.e_nuc)
    end
    println(io)
end

function make_mol(;Z=missing, coords=missing, gal_arr=missing, types=missing, nspin=1, niters=50, mix=0.5, mixing_mode=:pulay, conv_thr=1e-8, nel=missing, exc = missing, funlist = missing, gga=false, exc = 0.0, VALS = zeros(Float64, 0,0), VECTS = zeros(Complex{Float64}, 0,0,0), etot=0.0, e_vxc=0.0, e_hart=0.0, e_exx=0.0, e_ke=0.0, e_nuc=0.0, converged=false )
    
    if !ismissing(types) && ismissing(Z)
        types = Symbol.(types)
        Z = Float64[]
        for t in types
            push!(Z, zatoms[t])
        end
    elseif !ismissing(Z)
        if !ismissing(types)
            println("warning, types data ignored, Z takes precedence")
        end
        types = []
        for z in Z
            push!(types,atoms[ Int64(floor(z+1e-12))])
        end
    end

    if ismissing(Z) || ismissing(coords) || ismissing(gal_arr)
        println("key info missing Z coords gal_arr are usually necessary")
        Z = ones(1)
        coords = [0.0 0.0 0.0]
        gal_arr = [ ChebyshevDFT.Galerkin.makegal(30, 0, 20.0)]
    end
    nat = size(coords)[1]
    if length(Z) != nat || length(gal_arr) != nat
        println("error with agreement between coords, Z and gal_arr")
    end
    
    rmax = Float64[]
    for g in gal_arr
        push!(rmax, g.rmax)
    end
    if ismissing(nel)
        nel = sum(Z)
    end
    if nspin == 2
        if ismissing(nupdn)
            nupdn = [nel/2, nel/2]
        end
    end
    dq = sum(Z) - nel
    
    
    return mol_data(gal_arr, nat, rmax, Z, types, coords, nspin, niters, mix, mixing_mode, conv_thr, nel, dq, nupdn, exc, funlist, gga, exx, VALS, VECTS, etot, e_vxc, e_hart, e_exx, e_ke, e_nuc, converged)
    
end


end #end module
