


using ChebyshevDFT
using Test
using Suppressor
using LinearAlgebra


tol_var=1e-5

#note this test takes longer
@testset "test pbe0" begin

    @suppress begin    
        #see https://pubs.aip.org/aip/jcp/article/71/10/4142/530273/Piecewise-polynomial-configuration-interaction
        # J. Chem. Phys. 71, 41424163 (1979)
        #info on L-dependent Helium CI terms

        #see also https://arxiv.org/pdf/1207.7284.pdf table IV

        #see also table 7.1 in MOLECULAR ELECTRONIC-STRUCTURE THEORY
        
        gal8 = ChebyshevDFT.Galerkin.makegal(100, 0, 20.0, α = -0.1, M = 400);
        dat = ChebyshevDFT.GalerkinDFT.dft(; fill_str = "1 0 0 1.0 0.0", g = gal8,Z = 1.0, niters = 100, mix = 0.7, exc=:pbe, exx=0.25)

        @test abs(dat.etot - -0.501321975836795) < 1e-5
        
        #note, convergence is slow with l and n
    end    
end

