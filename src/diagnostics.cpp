/*
Methods for calculating diagnositics for aPIC, e.g. gyrofrequencies etc.

Copyright 2026 Finnish Meteorological Institute.

This program is free software: you can redistribute it
and/or modify it under the terms of the GNU General Public
License as published by the Free Software Foundation,
either version 3 of the License, or (at your option) any
later version.

This program is distributed in the hope that it will be
useful, but WITHOUT ANY WARRANTY; without even the implied
warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR
PURPOSE. See the GNU General Public License for more details.

You should have received a copy of the GNU General Public
License along with this program. If not, see
<https://www.gnu.org/licenses/>.


Author(s): David Phillips
*/

#include <diagnostics.h>
#include <math_functions.h>
#include <particles.h>
#include <gmres.h>
#include <matrix.h>

#include <AMReX_REAL.H>
#include <AMReX_MultiFab.H>
#include <AMReX_Print.H>

#include <vector>

using namespace amrex;

Real max_spd(const myPContainer& pContainer) {
   constexpr int lev = 0;
   
   Real max_spd = 0.0;
   for (myPIterConst pti(pContainer,lev); pti.isValid(); ++pti) {
      const myAoS& particles = pti.GetArrayOfStructs();
      
      for (const myPType& p : particles) {
         Real spd = std::sqrt(
                                     math::square(p.rdata(pExtra_real_ind::vx_i)) + 
                                     math::square(p.rdata(pExtra_real_ind::vy_i)) + 
                                     math::square(p.rdata(pExtra_real_ind::vz_i)));
         max_spd = std::max(max_spd, spd);
      }
   }
   
   return max_spd;
}

std::vector<std::pair<Real,Real>> gyro_freq_range_all(const MultiFab& B_fx, const MultiFab& B_fy, const MultiFab& B_fz, const std::vector<Population>& pop_list) {
   const MultiFab B_c = face2cell(B_fx, B_fy, B_fz);

   ReduceOps<ReduceOpMin, ReduceOpMax> reduce_op;
   ReduceData<Real, Real> reduce_data(reduce_op);

   for (MFIter mfi(B_c); mfi.isValid(); ++mfi) {
      const Box& bx_c = mfi.validbox();
      
      const Array4<const Real>& B_c_array { B_c.const_array(mfi) };
      
      reduce_op.eval(bx_c, reduce_data, [&](int ii, int jj, int kk) {
         Real norm2 = 0.0;
         
         for (int nn = 0; nn < B_c.nComp(); ++nn) {
            norm2 += B_c_array(ii,jj,kk,nn) * B_c_array(ii,jj,kk,nn);
         }
         
         Real norm = std::sqrt(norm2);
         
         return GpuTuple<Real, Real>{norm, norm};
      });
   }
   
   Real
      B_min = get<0>(reduce_data.value()),
      B_max = get<1>(reduce_data.value());
   
   std::vector<std::pair<Real,Real>> gyros;
   
   for (const Population& pop : pop_list) {
      std::pair<Real,Real> tmp = {
         B_min*std::abs(pop.charge)/(2*M_PI*pop.mass),
         B_max*std::abs(pop.charge)/(2*M_PI*pop.mass)
      };
      gyros.push_back(tmp);
   }

   return gyros;
}

std::pair<Real,Real> gyro_radius_range(const MultiFab& B_fx, const MultiFab& B_fy, const MultiFab& B_fz, const myPContainer& pContainer, const Population& pop) {
   constexpr int lev = 0;

   // Initialise with largest and smallest possible value
   std::pair<Real,Real> gyro_rad_range = {
      std::numeric_limits<Real>::max(),
      std::numeric_limits<Real>::lowest()
   };

   const Geometry& geom = pContainer.Geom(lev);
   
   const GpuArray<Real,3>
      dom_min = geom.ProbLoArray(),
      dx = geom.CellSizeArray();
   
   for (myPIterConst pti(pContainer,lev); pti.isValid(); ++pti) {
      const myAoS& particles = pti.GetArrayOfStructs();

      const Array4<const Real>& B_fx_array = B_fx.const_array(pti);
      const Array4<const Real>& B_fy_array = B_fy.const_array(pti);
      const Array4<const Real>& B_fz_array = B_fz.const_array(pti);

      for (const myPType& p : particles) {
         const RealVect pos = {p.pos(0), p.pos(1), p.pos(2)};
         const RealVect v_i = {
            p.rdata(pExtra_real_ind::vx_i),
            p.rdata(pExtra_real_ind::vy_i),
            p.rdata(pExtra_real_ind::vz_i)
         };
         
         RealVect B_p = face2r(B_fx_array, B_fy_array, B_fz_array, pos, dx, dom_min);
         
         Real
            B_mag = math::norm(B_p),
            v_perp = math::norm(math::cross(v_i, B_p))/B_mag,
            gyro_radius = pop.mass*v_perp/(B_mag*std::abs(pop.charge));

         Real& tmp_min = std::get<0>(gyro_rad_range);
         Real& tmp_max = std::get<1>(gyro_rad_range);
         
         tmp_min = std::min(tmp_min, gyro_radius);
         tmp_max = std::max(tmp_max, gyro_radius);
      }
   }

   return gyro_rad_range;
}

std::pair<Real,Real> plasma_freq(const std::vector<myPContainer>& pContainer_list, const std::vector<Population>& pop_list) {
   if (pContainer_list.size() == 0) { return std::make_pair<Real,Real>(0,0); }
   
   constexpr int lev = 0;
   
   const BoxArray& ba = pContainer_list[0].ParticleBoxArray(lev);
   const DistributionMapping& dm = pContainer_list[0].ParticleDistributionMap(lev);
   
   MultiFab rho_electron(ba, dm, 1, AMReXConst::nghost);

   accumulateElectronDensity(rho_electron, pContainer_list, pop_list);

   Real
      n_e_min = rho_electron.min(0),
      n_e_max = rho_electron.max(0);

   std::pair<Real,Real> p_freq = {
      std::sqrt(n_e_min*math::square(PhysConst::q_e)*PhysConst::mass_ratio/(PhysConst::m_p*PhysConst::eps0)),
      std::sqrt(n_e_max*math::square(PhysConst::q_e)*PhysConst::mass_ratio/(PhysConst::m_p*PhysConst::eps0))
   };

   return p_freq;
}

void run_Diagnostics(const amrex::MultiFab& B_fx, const amrex::MultiFab& B_fy, const amrex::MultiFab& B_fz, const std::vector<myPContainer>& pContainer_list, const std::vector<Population>& pop_list, amrex::GpuArray<amrex::Real,3> dx, amrex::Real dt) {
   Real
      dx_min = dx[0],
      dx_max = dx[0];
   
   // dx can be different in different dimensions
   for (int ii = 1; ii < dx.size(); ++ii) {
      dx_min = std::min(dx_min, dx[ii]);
      dx_max = std::max(dx_max, dx[ii]);
   }
   
   std::vector<Real> max_spds = max_spd_all(pContainer_list);
   std::vector<std::pair<amrex::Real,amrex::Real>>
      gyro_freqs = gyro_freq_range_all(B_fx, B_fy, B_fz, pop_list),
      gyro_radii = gyro_radius_range_all(B_fx, B_fy, B_fz, pContainer_list, pop_list);
   std::pair<amrex::Real,amrex::Real> f_plasma = plasma_freq(pContainer_list, pop_list);
   std::pair<amrex::Real,amrex::Real> inertial_electron = {
      PhysConst::c/std::get<0>(f_plasma),
      PhysConst::c/std::get<1>(f_plasma)
   };

   for (size_t nn = 0; nn < pContainer_list.size(); ++nn) {
      auto& pop = pop_list[nn];
      auto& pContainer = pContainer_list[nn];
      Print() << "Population: " << pop.name << std::endl;
      if (pop.electron) {
         Print() << "Type: Electron" << std::endl;
      } else {
         Print() << "Type: Ion" << std::endl;
      }
      Print() << "Max particle speed: " << max_spds[nn] << " m/s = " << max_spds[nn]*dt/dx_min << " dx/dt" << std::endl
              << "Gyro frequency:" << std::endl
              << "Min: " << std::get<0>(gyro_freqs[nn]) << " Hz = " << 1/(std::get<0>(gyro_freqs[nn])*dt) << " dt" << std::endl
              << "Max: " << std::get<1>(gyro_freqs[nn]) << " Hz = " << 1/(std::get<1>(gyro_freqs[nn])*dt) << " dt" << std::endl
              << "Gyro radius:" << std::endl
              << "Min: " << std::get<0>(gyro_radii[nn]) << " m = " << std::get<0>(gyro_radii[nn])/dx_max << " dx" << std::endl
              << "Max: " << std::get<1>(gyro_radii[nn]) << " m = " << std::get<1>(gyro_radii[nn])/dx_min << " dx" << std::endl << std::endl;
   }
   Print() << "Plasma frequency:" << std::endl
           << "Min: " << std::get<0>(f_plasma) << " Hz = " << 1/(std::get<0>(f_plasma)*dt) << " dt" << std::endl
           << "Max: " << std::get<1>(f_plasma) << " Hz = " << 1/(std::get<1>(f_plasma)*dt) << " dt" << std::endl
           << "Electron Inertial Length:" << std::endl
           << "Min: " << std::get<0>(inertial_electron) << " m = " << std::get<0>(inertial_electron)/dx_max << " dx" << std::endl
           << "Max: " << std::get<1>(inertial_electron) << " m = " << std::get<1>(inertial_electron)/dx_min << " dx" << std::endl << std::endl;
}

void view_MultiFab(const MultiFab& mf, int ind) {
   for (MFIter mfi(mf); mfi.isValid(); ++mfi) {
      const FArrayBox& mf_data { mf[mfi] };
      
      const IntVect len_mf = mf_data.length();
      
      const int total_mf = math::product(len_mf);
      
      const std::span<const Real>
         mf_span(mf_data.dataPtr(0), total_mf*mf.nComp());

      if (ind == -1) {
         for (int ii=0; ii<total_mf*mf.nComp(); ++ii) {
            Print() << mf_span[ii] << std::endl;
         }
      } else {
         Print() << mf_span[ind] << std::endl;
      }
   }
}
