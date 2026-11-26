/*
Header for diagnostic methods for aPIC.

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

#ifndef DIAGNOSTICS_H_
#define DIAGNOSTICS_H_

#include <operators.h>
#include <particles.h>
#include <matrix.h>

#include <AMReX_REAL.H>
#include <AMReX_MultiFab.H>
#include <AMReX_MultiFabUtil.H>

#include <vector>

// Compute maximum particle speed
amrex::Real max_spd(const myPContainer& pContainer);

inline std::vector<amrex::Real> max_spd_all(const std::vector<myPContainer>& pContainer_list) {
   std::vector<amrex::Real> ret;

   for (const myPContainer& pContainer : pContainer_list) {
      ret.push_back(max_spd(pContainer));
   }

   return ret;
}

// Compute minimum and maximum gyrofrequency for each population
std::vector<std::pair<amrex::Real,amrex::Real>> gyro_freq_range_all(const amrex::MultiFab& B_fx, const amrex::MultiFab& B_fy, const amrex::MultiFab& B_fz, const std::vector<Population>& pop_list);

// Compute minimum and maximum gyroradius for single population
std::pair<amrex::Real,amrex::Real> gyro_radius_range(const amrex::MultiFab& B_fx, const amrex::MultiFab& B_fy, const amrex::MultiFab& B_fz, const myPContainer& pContainer, const Population& pop);

// Compute minimum and maximum gyroradius for each population
inline std::vector<std::pair<amrex::Real,amrex::Real>> gyro_radius_range_all(const amrex::MultiFab& B_fx, const amrex::MultiFab& B_fy, const amrex::MultiFab& B_fz, const std::vector<myPContainer>& pContainer_list, const std::vector<Population>& pop_list) {
   std::vector<std::pair<amrex::Real,amrex::Real>> ret;

   for (size_t nn = 0; nn < pContainer_list.size(); ++nn) {
      const myPContainer& pContainer = pContainer_list[nn];
      const Population& pop = pop_list[nn];
      std::pair<amrex::Real,amrex::Real> tmp = gyro_radius_range(B_fx, B_fy, B_fz, pContainer, pop);
      ret.push_back(tmp);
   }
   
   return ret;
}

// Compute minimum and maximum plasma frequency
std::pair<amrex::Real,amrex::Real> plasma_freq(const std::vector<myPContainer>& pContainer_list, const std::vector<Population>& pop_list);

void run_Diagnostics(const amrex::MultiFab& B_fx, const amrex::MultiFab& B_fy, const amrex::MultiFab& B_fz, const std::vector<myPContainer>& pContainer_list, const std::vector<Population>& pop_list, amrex::GpuArray<amrex::Real,3> dx, amrex::Real dt);

// Various data container viewers for debugging
void view_MultiFab(const amrex::MultiFab& mf, int ind = 0);

#endif
