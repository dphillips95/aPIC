/*
Mathematical functions for aPIC.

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


Author(s): David Phillips, Ilja Honkonen
*/

#ifndef MATH_FUNCTIONS_H_
#define MATH_FUNCTIONS_H_

#include <AMReX_REAL.H>
#include <AMReX_MultiFab.H>

#include <cmath>
#include <numeric>
#include <span>

namespace math {
   inline auto square(){ return 0; }
   auto square(const auto& x) {
      if constexpr(requires{ x[0]; }) {
         std::remove_cvref_t<decltype(x[0])> ret{0};
         for (const auto& y: x) ret += square(y);
         return ret;
      } else {
         return x*x;
      }
   }
   
   auto square(const auto& x, const auto&... rest) {
      return square(x) + square(rest...);
   }
   template <class T> T square(std::initializer_list<T> x) {
      T ret{0};
      for (const auto& y: x) ret += y;
      return ret;
   }
   
   auto norm(const auto&... x) {
      using std::sqrt;
      return sqrt(square(x...));
   }
   template <class T> T norm(std::initializer_list<T> x) {
      using std::sqrt;
      return sqrt(square(x));
   }

   inline auto product(){ return 1; }
   auto product(const auto& x) {
      if constexpr(requires{ x[0]; }) {
         std::remove_cvref_t<decltype(x[0])> ret{1};
         for (const auto& y: x) ret *= y;
         return ret;
      } else {
         return x;
      }
   }
   auto product(const auto& x, const auto&... rest) {
      return product(x) * product(rest...);
   }
   template <class T> T product(std::initializer_list<T> x) {
      T ret{1};
      for (const auto& y: x) ret *= y;
      return ret;
   }
}

inline void view_MultiFab(const amrex::MultiFab& mf, int ind = 0) {
   for (amrex::MFIter mfi(mf); mfi.isValid(); ++mfi) {
      const amrex::FArrayBox& mf_data { mf[mfi] };
      
      const amrex::IntVect len_mf = mf_data.length();
      
      const int total_mf = math::product(len_mf);
      
      const std::span<const amrex::Real>
         mf_span(mf_data.dataPtr(0), total_mf*mf.nComp());

      if (ind == -1) {
         for (int ii=0; ii<total_mf*mf.nComp(); ++ii) {
            amrex::Print() << mf_span[ii] << std::endl;
         }
      } else {
         amrex::Print() << mf_span[ind] << std::endl;
      }
   }
}

#endif
