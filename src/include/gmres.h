/*
Header for GMRES, containing linear operator and vector classes for aPIC.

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

#ifndef GMRES_H_
#define GMRES_H_

#include <diagnostics.h>
#include <particles.h>
#include <constants.h>
#include <math_functions.h>
#include <matrix.h>
#include <operators.h>

#include <AMReX_REAL.H>
#include <AMReX_GMRES.H>
#include <AMReX_iMultiFab.H>

#include <AMReX_Print.H>

#include <cmath>

// GMRES "vector" class; consists of B and E MultiFabs
// Due to staggered grid, face B multiFabs are separated while node E is kept together
class BE {
private:
   amrex::DistributionMapping m_dm;
   int m_nghost;
   amrex::Periodicity m_period;
   amrex::BoxArray m_ba;
   amrex::MultiFab m_B_fx;
   amrex::MultiFab m_B_fy;
   amrex::MultiFab m_B_fz;
   amrex::MultiFab m_E_n;
   std::unique_ptr<amrex::iMultiFab> m_omask_Bfx;
   std::unique_ptr<amrex::iMultiFab> m_omask_Bfy;
   std::unique_ptr<amrex::iMultiFab> m_omask_Bfz;
   std::unique_ptr<amrex::iMultiFab> m_omask_En;
public:
   BE() {}
   
   BE(const amrex::BoxArray& ba, const amrex::DistributionMapping& dm, const int nghost, const amrex::Periodicity period) : m_dm(dm), m_nghost(nghost), m_period(period) {
      m_B_fx = amrex::MultiFab(convert(ba,AMReXConst::btype_fx),dm,1,nghost);
      m_B_fy = amrex::MultiFab(convert(ba,AMReXConst::btype_fy),dm,1,nghost);
      m_B_fz = amrex::MultiFab(convert(ba,AMReXConst::btype_fz),dm,1,nghost);
      m_E_n = amrex::MultiFab(convert(ba,AMReXConst::btype_n),dm,3,nghost);
      this->setVal(0.0);

      m_ba = convert(ba,AMReXConst::btype_c);
      
      m_omask_Bfx = amrex::OwnerMask(m_B_fx, m_period, this->vectghost());
      m_omask_Bfy = amrex::OwnerMask(m_B_fy, m_period, this->vectghost());
      m_omask_Bfz = amrex::OwnerMask(m_B_fz, m_period, this->vectghost());
      m_omask_En = amrex::OwnerMask(m_E_n, m_period, this->vectghost());
   }

   BE(const BE&) = delete;
   BE& operator=(const BE&) = delete;

   BE(BE&&) = default;
   BE& operator=(BE&&) = default;

   // Create new vector with matching structure
   BE copy_dim() const {
      BE new_BE(m_ba, m_dm, m_nghost, m_period);

      return new_BE;
   }

   // Create new vector with matching structure, with different number of ghost cells
   BE copy_dim(int nghost) const {
      BE new_BE(m_ba, m_dm, nghost, m_period);
      
      return new_BE;
   }

   const amrex::BoxArray& getBoxArray() const { return m_ba; }
   const amrex::DistributionMapping& getDistributionMap() const { return m_dm; }
   const amrex::Periodicity& getPeriod() const { return m_period; }
   
   const amrex::MultiFab& getB_fx_const() const { return m_B_fx; }
   const amrex::MultiFab& getB_fy_const() const { return m_B_fy; }
   const amrex::MultiFab& getB_fz_const() const { return m_B_fz; }
   const amrex::MultiFab& getE_n_const()  const { return m_E_n;  }

   amrex::MultiFab& getB_fx() { return m_B_fx; }
   amrex::MultiFab& getB_fy() { return m_B_fy; }
   amrex::MultiFab& getB_fz() { return m_B_fz; }
   amrex::MultiFab& getE_n()  { return m_E_n;  }

   const amrex::iMultiFab& getOmaskB_fx_const() const { return *m_omask_Bfx; }
   const amrex::iMultiFab& getOmaskB_fy_const() const { return *m_omask_Bfy; }
   const amrex::iMultiFab& getOmaskB_fz_const() const { return *m_omask_Bfz; }
   const amrex::iMultiFab& getOmaskE_n_const() const { return *m_omask_En; }
   
   // Return number of ghost cells
   int nghost() const { return m_nghost; }

   // Return ghost cells as IntVect
   amrex::IntVect vectghost() const {
      return amrex::IntVect{m_nghost, m_nghost, m_nghost};
   }
   
   static void Copy_Bfx(BE& lhs, const amrex::MultiFab& rhs) {
      amrex::MultiFab::Copy(lhs.m_B_fx, rhs, 0, 0, 1, rhs.nGrow());
   }
   static void Copy_Bfy(BE& lhs, const amrex::MultiFab& rhs) {
      amrex::MultiFab::Copy(lhs.m_B_fy, rhs, 0, 0, 1, rhs.nGrow());
   }
   static void Copy_Bfz(BE& lhs, const amrex::MultiFab& rhs) {
      amrex::MultiFab::Copy(lhs.m_B_fz, rhs, 0, 0, 1, rhs.nGrow());
   }
   static void Copy_En(BE& lhs, const amrex::MultiFab& rhs) {
      amrex::MultiFab::Copy(lhs.m_E_n, rhs, 0, 0, 3, rhs.nGrow());
   }

   static void Copy_Bfx(BE& lhs, const amrex::MultiFab& rhs, int nghost) {
      amrex::MultiFab::Copy(lhs.m_B_fx, rhs, 0, 0, 1, nghost);
   }
   static void Copy_Bfy(BE& lhs, const amrex::MultiFab& rhs, int nghost) {
      amrex::MultiFab::Copy(lhs.m_B_fy, rhs, 0, 0, 1, nghost);
   }
   static void Copy_Bfz(BE& lhs, const amrex::MultiFab& rhs, int nghost) {
      amrex::MultiFab::Copy(lhs.m_B_fz, rhs, 0, 0, 1, nghost);
   }
   static void Copy_En(BE& lhs, const amrex::MultiFab& rhs, int nghost) {
      amrex::MultiFab::Copy(lhs.m_E_n, rhs, 0, 0, 3, nghost);
   }
   
   static void Copy(BE& lhs, const BE& rhs) {
      BE::Copy_Bfx(lhs, rhs.m_B_fx);
      BE::Copy_Bfy(lhs, rhs.m_B_fy);
      BE::Copy_Bfz(lhs, rhs.m_B_fz);
      BE::Copy_En(lhs, rhs.m_E_n);
   }
   
   static void Copy(BE& lhs, const BE& rhs, int nghost) {
      BE::Copy_Bfx(lhs, rhs.m_B_fx, nghost);
      BE::Copy_Bfy(lhs, rhs.m_B_fy, nghost);
      BE::Copy_Bfz(lhs, rhs.m_B_fz, nghost);
      BE::Copy_En(lhs, rhs.m_E_n, nghost);
   }

   void apply_BCs() {
      // Match "valid" nodal data shared across boxes
      sync_mf(m_B_fx, m_period);
      sync_mf(m_B_fy, m_period);
      sync_mf(m_B_fz, m_period);
      sync_mf(m_E_n,  m_period);
   }
   
   static amrex::Real dotProduct(const BE& v1, const BE& v2) {
      amrex::Real dot_Bfx = amrex::MultiFab::Dot(*v1.m_omask_Bfx, v1.m_B_fx, 0, v2.m_B_fx, 0, 1, v1.nghost());
      amrex::Real dot_Bfy = amrex::MultiFab::Dot(*v1.m_omask_Bfy, v1.m_B_fy, 0, v2.m_B_fy, 0, 1, v1.nghost());
      amrex::Real dot_Bfz = amrex::MultiFab::Dot(*v1.m_omask_Bfz, v1.m_B_fz, 0, v2.m_B_fz, 0, 1, v1.nghost());
      amrex::Real dot_En = amrex::MultiFab::Dot(*v1.m_omask_En, v1.m_E_n, 0, v2.m_E_n, 0, 3, v1.nghost());
      
      // Rescale B and E with mu0 and eps0 to avoid bias
      // amrex::Real res = (dot_Bfx + dot_Bfy + dot_Bfz)/PhysConst::mu0 + dot_En*PhysConst::eps0;
      amrex::Real res = dot_Bfx + dot_Bfy + dot_Bfz + dot_En;
      
      return res;
   }

   static amrex::Real dotProduct(const BE& v1, const BE& v2, int nghost) {
      amrex::Real dot_Bfx = amrex::MultiFab::Dot(*v1.m_omask_Bfx, v1.m_B_fx, 0, v2.m_B_fx, 0, 1, nghost);
      amrex::Real dot_Bfy = amrex::MultiFab::Dot(*v1.m_omask_Bfy, v1.m_B_fy, 0, v2.m_B_fy, 0, 1, nghost);
      amrex::Real dot_Bfz = amrex::MultiFab::Dot(*v1.m_omask_Bfz, v1.m_B_fz, 0, v2.m_B_fz, 0, 1, nghost);
      amrex::Real dot_En = amrex::MultiFab::Dot(*v1.m_omask_En, v1.m_E_n, 0, v2.m_E_n, 0, 3, nghost);
      
      // Rescale B and E with mu0 and eps0 to avoid bias
      // amrex::Real res = (dot_Bfx + dot_Bfy + dot_Bfz)/PhysConst::mu0 + dot_En*PhysConst::eps0;
      amrex::Real res = dot_Bfx + dot_Bfy + dot_Bfz + dot_En;
      
      return res;
   }

   static void Saxpy_Bfx(BE& lhs, const amrex::MultiFab& rhs_Bfx, amrex::Real a = 1) {
      amrex::MultiFab::Saxpy(lhs.m_B_fx, a, rhs_Bfx, 0, 0, 1, rhs_Bfx.nGrow());
   }
   static void Saxpy_Bfy(BE& lhs, const amrex::MultiFab& rhs_Bfy, amrex::Real a = 1) {
      amrex::MultiFab::Saxpy(lhs.m_B_fy, a, rhs_Bfy, 0, 0, 1, rhs_Bfy.nGrow());
   }
   static void Saxpy_Bfz(BE& lhs, const amrex::MultiFab& rhs_Bfz, amrex::Real a = 1) {
      amrex::MultiFab::Saxpy(lhs.m_B_fz, a, rhs_Bfz, 0, 0, 1, rhs_Bfz.nGrow());
   }
   static void Saxpy_En(BE& lhs, const amrex::MultiFab& rhs_En, amrex::Real a = 1) {
      amrex::MultiFab::Saxpy(lhs.m_E_n, a, rhs_En, 0, 0, 3, rhs_En.nGrow());
   }
   // Add all B fields at once
   static void Saxpy_B(BE& lhs, const std::array<amrex::MultiFab,3>& B_f, amrex::Real a = 1) {
      BE::Saxpy_Bfx(lhs, B_f[0], a);
      BE::Saxpy_Bfy(lhs, B_f[1], a);
      BE::Saxpy_Bfz(lhs, B_f[2], a);
   }
   
   static void Saxpy(BE& lhs, const BE& rhs, amrex::Real a = 1) {
      BE::Saxpy_Bfx(lhs, rhs.m_B_fx, a);
      BE::Saxpy_Bfy(lhs, rhs.m_B_fy, a);
      BE::Saxpy_Bfz(lhs, rhs.m_B_fz, a);
      BE::Saxpy_En(lhs, rhs.m_E_n, a);
   }

   // Include nghost ghost cells
   static void Saxpy_Bfx(BE& lhs, const amrex::MultiFab& rhs_Bfx, int nghost, amrex::Real a = 1) {
      amrex::MultiFab::Saxpy(lhs.m_B_fx, a, rhs_Bfx, 0, 0, 1, nghost);
   }
   static void Saxpy_Bfy(BE& lhs, const amrex::MultiFab& rhs_Bfy, int nghost, amrex::Real a = 1) {
      amrex::MultiFab::Saxpy(lhs.m_B_fy, a, rhs_Bfy, 0, 0, 1, nghost);
   }
   static void Saxpy_Bfz(BE& lhs, const amrex::MultiFab& rhs_Bfz, int nghost, amrex::Real a = 1) {
      amrex::MultiFab::Saxpy(lhs.m_B_fz, a, rhs_Bfz, 0, 0, 1, nghost);
   }
   static void Saxpy_En(BE& lhs, const amrex::MultiFab& rhs_En, int nghost, amrex::Real a = 1) {
      amrex::MultiFab::Saxpy(lhs.m_E_n, a, rhs_En, 0, 0, 3, nghost);
   }
   // Add all B fields at once
   static void Saxpy_B(BE& lhs, const std::array<amrex::MultiFab,3>& B_f, int nghost, amrex::Real a = 1) {
      BE::Saxpy_Bfx(lhs, B_f[0], nghost, a);
      BE::Saxpy_Bfy(lhs, B_f[1], nghost, a);
      BE::Saxpy_Bfz(lhs, B_f[2], nghost, a);
   }

   // 
   static void Saxpy(BE& lhs, const BE& rhs, int nghost, amrex::Real a = 1) {
      BE::Saxpy_Bfx(lhs, rhs.m_B_fx, nghost, a);
      BE::Saxpy_Bfy(lhs, rhs.m_B_fy, nghost, a);
      BE::Saxpy_Bfz(lhs, rhs.m_B_fz, nghost, a);
      BE::Saxpy_En(lhs, rhs.m_E_n, nghost, a);
   }

   static void linComb_Bfx(BE& lhs, amrex::Real a, const amrex::MultiFab& rhs_a_Bfx, amrex::Real b, const amrex::MultiFab& rhs_b_Bfx) {
      amrex::MultiFab::LinComb(lhs.m_B_fx, a, rhs_a_Bfx, 0, b, rhs_b_Bfx, 0, 0, 1, rhs_a_Bfx.nGrow());
   }
   static void linComb_Bfy(BE& lhs, amrex::Real a, const amrex::MultiFab& rhs_a_Bfy, amrex::Real b, const amrex::MultiFab& rhs_b_Bfy) {
      amrex::MultiFab::LinComb(lhs.m_B_fy, a, rhs_a_Bfy, 0, b, rhs_b_Bfy, 0, 0, 1, rhs_a_Bfy.nGrow());
   }
   static void linComb_Bfz(BE& lhs, amrex::Real a, const amrex::MultiFab& rhs_a_Bfz, amrex::Real b, const amrex::MultiFab& rhs_b_Bfz) {
      amrex::MultiFab::LinComb(lhs.m_B_fz, a, rhs_a_Bfz, 0, b, rhs_b_Bfz, 0, 0, 1, rhs_a_Bfz.nGrow());
   }
   static void linComb_En(BE& lhs, amrex::Real a, const amrex::MultiFab& rhs_a_En, amrex::Real b, const amrex::MultiFab& rhs_b_En) {
      amrex::MultiFab::LinComb(lhs.m_E_n, a, rhs_a_En, 0, b, rhs_b_En, 0, 0, 3, rhs_a_En.nGrow());
   }
   
   static void linComb(BE& lhs, amrex::Real a, const BE& rhs_a, amrex::Real b, const BE& rhs_b) {
      BE::linComb_Bfx(lhs, a, rhs_a.m_B_fx, b, rhs_b.m_B_fx);
      BE::linComb_Bfy(lhs, a, rhs_a.m_B_fy, b, rhs_b.m_B_fy);
      BE::linComb_Bfz(lhs, a, rhs_a.m_B_fz, b, rhs_b.m_B_fz);
      BE::linComb_En(lhs, a, rhs_a.m_E_n, b, rhs_b.m_E_n);
   }

   static void linComb_Bfx(BE& lhs, amrex::Real a, const amrex::MultiFab& rhs_a_Bfx, amrex::Real b, const amrex::MultiFab& rhs_b_Bfx, int nghost) {
      amrex::MultiFab::LinComb(lhs.m_B_fx, a, rhs_a_Bfx, 0, b, rhs_b_Bfx, 0, 0, 1, nghost);
   }
   static void linComb_Bfy(BE& lhs, amrex::Real a, const amrex::MultiFab& rhs_a_Bfy, amrex::Real b, const amrex::MultiFab& rhs_b_Bfy, int nghost) {
      amrex::MultiFab::LinComb(lhs.m_B_fy, a, rhs_a_Bfy, 0, b, rhs_b_Bfy, 0, 0, 1, nghost);
   }
   static void linComb_Bfz(BE& lhs, amrex::Real a, const amrex::MultiFab& rhs_a_Bfz, amrex::Real b, const amrex::MultiFab& rhs_b_Bfz, int nghost) {
      amrex::MultiFab::LinComb(lhs.m_B_fz, a, rhs_a_Bfz, 0, b, rhs_b_Bfz, 0, 0, 1, nghost);
   }
   static void linComb_En(BE& lhs, amrex::Real a, const amrex::MultiFab& rhs_a_En, amrex::Real b, const amrex::MultiFab& rhs_b_En, int nghost) {
      amrex::MultiFab::LinComb(lhs.m_E_n, a, rhs_a_En, 0, b, rhs_b_En, 0, 0, 3, nghost);
   }
   
   static void linComb(BE& lhs, amrex::Real a, const BE& rhs_a, amrex::Real b, const BE& rhs_b, int nghost) {
      BE::linComb_Bfx(lhs, a, rhs_a.m_B_fx, b, rhs_b.m_B_fx, nghost);
      BE::linComb_Bfy(lhs, a, rhs_a.m_B_fy, b, rhs_b.m_B_fy, nghost);
      BE::linComb_Bfz(lhs, a, rhs_a.m_B_fz, b, rhs_b.m_B_fz, nghost);
      BE::linComb_En(lhs, a, rhs_a.m_E_n, b, rhs_b.m_E_n, nghost);
   }
   
   static void Divide_Bfx(BE& lhs, const amrex::MultiFab& rhs_Bfx) {
      amrex::MultiFab::Divide(lhs.m_B_fx, rhs_Bfx, 0, 0, 1, rhs_Bfx.nGrow());
   }
   static void Divide_Bfy(BE& lhs, const amrex::MultiFab& rhs_Bfy) {
      amrex::MultiFab::Divide(lhs.m_B_fy, rhs_Bfy, 0, 0, 1, rhs_Bfy.nGrow());
   }
   static void Divide_Bfz(BE& lhs, const amrex::MultiFab& rhs_Bfz) {
      amrex::MultiFab::Divide(lhs.m_B_fz, rhs_Bfz, 0, 0, 1, rhs_Bfz.nGrow());
   }
   static void Divide_En(BE& lhs, const amrex::MultiFab& rhs_En) {
      amrex::MultiFab::Divide(lhs.m_E_n, rhs_En, 0, 0, 3, rhs_En.nGrow());
   }

   static void Divide(BE& lhs, const BE& rhs) {
      BE::Divide_Bfx(lhs, rhs.m_B_fx);
      BE::Divide_Bfy(lhs, rhs.m_B_fy);
      BE::Divide_Bfz(lhs, rhs.m_B_fz);
      BE::Divide_En(lhs, rhs.m_E_n);
   }

   static void Divide_Bfx(BE& lhs, const amrex::MultiFab& rhs_Bfx, int nghost) {
      amrex::MultiFab::Divide(lhs.m_B_fx, rhs_Bfx, 0, 0, 1, nghost);
   }
   static void Divide_Bfy(BE& lhs, const amrex::MultiFab& rhs_Bfy, int nghost) {
      amrex::MultiFab::Divide(lhs.m_B_fy, rhs_Bfy, 0, 0, 1, nghost);
   }
   static void Divide_Bfz(BE& lhs, const amrex::MultiFab& rhs_Bfz, int nghost) {
      amrex::MultiFab::Divide(lhs.m_B_fz, rhs_Bfz, 0, 0, 1, nghost);
   }
   static void Divide_En(BE& lhs, const amrex::MultiFab& rhs_En, int nghost) {
      amrex::MultiFab::Divide(lhs.m_E_n, rhs_En, 0, 0, 3, nghost);
   }

   static void Divide(BE& lhs, const BE& rhs, int nghost) {
      BE::Divide_Bfx(lhs, rhs.m_B_fx, nghost);
      BE::Divide_Bfy(lhs, rhs.m_B_fy, nghost);
      BE::Divide_Bfz(lhs, rhs.m_B_fz, nghost);
      BE::Divide_En(lhs, rhs.m_E_n, nghost);
   }
   
   amrex::Real norm2() const {
      return std::sqrt(this->dotProduct((*this),(*this),0));
   }

   void mult_Bfx(amrex::Real fac) {
      m_B_fx.mult(fac);
   }
   void mult_Bfy(amrex::Real fac) {
      m_B_fy.mult(fac);
   }
   void mult_Bfz(amrex::Real fac) {
      m_B_fz.mult(fac);
   }
   void mult_En(amrex::Real fac) {
      m_E_n.mult(fac);
   }
   void mult_Bf(amrex::Real fac) {
      this->mult_Bfx(fac);
      this->mult_Bfy(fac);
      this->mult_Bfz(fac);
   }
   
   void mult(amrex::Real fac) {
      this->mult_Bf(fac);
      this->mult_En(fac);
   }
   
   void setVal_Bfx(amrex::Real val) {
      m_B_fx.setVal(val);
   }
   void setVal_Bfy(amrex::Real val) {
      m_B_fy.setVal(val);
   }
   void setVal_Bfz(amrex::Real val) {
      m_B_fz.setVal(val);
   }
   void setVal_En(amrex::Real val) {
      m_E_n.setVal(val);
   }
   void setVal_Bf(amrex::Real val) {
      this->setVal_Bfx(val);
      this->setVal_Bfy(val);
      this->setVal_Bfz(val);
   }
   
   void setVal(amrex::Real val) {
      this->setVal_Bf(val);
      this->setVal_En(val);
   }

   // Apply given matrix to B data in x to give E data in Ax (curl B)
   // Note: Data is summed not overwritten
   template <typename T>
   static void apply_matrix_B2E(BE& Ax, const BE& x, const std::array<amrex::LayoutData<T>,3>& matA_B2E, amrex::Real fact) {
      amrex::MultiFab&       Ax_En { Ax.getE_n()       };
      const amrex::MultiFab& x_Bfx { x.getB_fx_const() };
      const amrex::MultiFab& x_Bfy { x.getB_fy_const() };
      const amrex::MultiFab& x_Bfz { x.getB_fz_const() };
      
      for (amrex::MFIter mfi(Ax_En); mfi.isValid(); ++mfi) {
         const T& matA_Bx2E_mf { matA_B2E[0][mfi] };
         const T& matA_By2E_mf { matA_B2E[1][mfi] };
         const T& matA_Bz2E_mf { matA_B2E[2][mfi] };
         
         amrex::FArrayBox&       Ax_En_data { Ax_En[mfi] };
         const amrex::FArrayBox& x_Bfx_data { x_Bfx[mfi] };
         const amrex::FArrayBox& x_Bfy_data { x_Bfy[mfi] };
         const amrex::FArrayBox& x_Bfz_data { x_Bfz[mfi] };
         
         const amrex::IntVect
            len_Ax_En = Ax_En_data.length(),
            len_x_Bfx = x_Bfx_data.length(),
            len_x_Bfy = x_Bfy_data.length(),
            len_x_Bfz = x_Bfz_data.length();
         
         const size_t
            total_Ax_En = math::product(len_Ax_En),
            total_x_Bfx = math::product(len_x_Bfx),
            total_x_Bfy = math::product(len_x_Bfy),
            total_x_Bfz = math::product(len_x_Bfz);
         
         std::span<amrex::Real> Ax_En_span(Ax_En_data.dataPtr(0), 3*total_Ax_En);
         const std::span<const amrex::Real>
            x_Bfx_span(x_Bfx_data.dataPtr(0), total_x_Bfx),
            x_Bfy_span(x_Bfy_data.dataPtr(0), total_x_Bfy),
            x_Bfz_span(x_Bfz_data.dataPtr(0), total_x_Bfz);
         
         BL_PROFILE_VAR("apply_matrix_B2E::mmult_add()", TIMER_mmult_add);
         matA_Bx2E_mf.mmult_add(Ax_En_span, x_Bfx_span, fact);
         matA_By2E_mf.mmult_add(Ax_En_span, x_Bfy_span, fact);
         matA_Bz2E_mf.mmult_add(Ax_En_span, x_Bfz_span, fact);
         BL_PROFILE_VAR_STOP(TIMER_mmult_add);
      }
   }
   
   // Apply given matrix to E data in x to give B data in Ax (curl E)
   // Note: Data is summed not overwritten
   template <typename U>
   static void apply_matrix_E2B(BE& Ax, const BE& x, const std::array<amrex::LayoutData<U>,3>& matA_E2B, amrex::Real fact) {
      amrex::MultiFab&       Ax_Bfx { Ax.getB_fx()     };
      amrex::MultiFab&       Ax_Bfy { Ax.getB_fy()     };
      amrex::MultiFab&       Ax_Bfz { Ax.getB_fz()     };
      const amrex::MultiFab& x_En   { x.getE_n_const() };
      
      for (amrex::MFIter mfi(x_En); mfi.isValid(); ++mfi) {
         const U& matA_E2Bx_mf { matA_E2B[0][mfi] };
         const U& matA_E2By_mf { matA_E2B[1][mfi] };
         const U& matA_E2Bz_mf { matA_E2B[2][mfi] };
         
         amrex::FArrayBox&       Ax_Bfx_data { Ax_Bfx[mfi] };
         amrex::FArrayBox&       Ax_Bfy_data { Ax_Bfy[mfi] };
         amrex::FArrayBox&       Ax_Bfz_data { Ax_Bfz[mfi] };
         const amrex::FArrayBox& x_En_data   { x_En[mfi]   };
         
         const amrex::IntVect
            len_Ax_Bfx = Ax_Bfx_data.length(),
            len_Ax_Bfy = Ax_Bfy_data.length(),
            len_Ax_Bfz = Ax_Bfz_data.length(),
            len_x_En   = x_En_data.length();
         
         const size_t
            total_Ax_Bfx = math::product(len_Ax_Bfx),
            total_Ax_Bfy = math::product(len_Ax_Bfy),
            total_Ax_Bfz = math::product(len_Ax_Bfz),
            total_x_En   = math::product(len_x_En);
         
         std::span<amrex::Real> Ax_Bfx_span(Ax_Bfx_data.dataPtr(0), total_Ax_Bfx);
         std::span<amrex::Real> Ax_Bfy_span(Ax_Bfy_data.dataPtr(0), total_Ax_Bfy);
         std::span<amrex::Real> Ax_Bfz_span(Ax_Bfz_data.dataPtr(0), total_Ax_Bfz);
         const std::span<const amrex::Real>
            x_En_span(x_En_data.dataPtr(0), 3*total_x_En);
         
         BL_PROFILE_VAR("apply_matrix_E2B::mmult_add()", TIMER_mmult_add);
         matA_E2Bx_mf.mmult_add(Ax_Bfx_span, x_En_span, fact);
         matA_E2By_mf.mmult_add(Ax_Bfy_span, x_En_span, fact);
         matA_E2Bz_mf.mmult_add(Ax_Bfz_span, x_En_span, fact);
         BL_PROFILE_VAR_STOP(TIMER_mmult_add);
      }
   }
   
   template <typename V>
   static void apply_matrix_E2E(BE& Ax, const BE& x, const amrex::LayoutData<V>& matA_E2E, amrex::Real fact) {
      amrex::MultiFab&       Ax_En { Ax.getE_n()      };
      const amrex::MultiFab& x_En  { x.getE_n_const() };
      
      for (amrex::MFIter mfi(x_En); mfi.isValid(); ++mfi) {
         const V& matA_E2E_mf { matA_E2E[mfi] };
         
         amrex::FArrayBox&       Ax_En_data { Ax_En[mfi] };
         const amrex::FArrayBox& x_En_data  { x_En[mfi]  };
         
         const amrex::IntVect
            len_Ax_En = Ax_En_data.length(),
            len_x_En  = x_En_data.length();
         
         const size_t
            total_Ax_En = math::product(len_Ax_En),
            total_x_En  = math::product(len_x_En);
         
         std::span<amrex::Real> Ax_En_span(Ax_En_data.dataPtr(0), 3*total_Ax_En);
         const std::span<const amrex::Real>
            x_En_span(x_En_data.dataPtr(0), 3*total_x_En);
         
         BL_PROFILE_VAR("apply_matrix_E2E::mmult_add()", TIMER_mmult_add);
         matA_E2E_mf.mmult_add(Ax_En_span, x_En_span, fact);
         BL_PROFILE_VAR_STOP(TIMER_mmult_add);
      }
   }

   // Return e^i, "vector" with 0 in all elements of Bf_x except 1 in one
   // Requires multifab index and spatial indices
   BE basis_vectorB_fx(const amrex::MFIter& mfi, const int x_ind, const int y_ind, const int z_ind) {
      BE ret = copy_dim();
      ret.setVal(0.0);

      amrex::MultiFab& B_fx = ret.getB_fx();
      
      const amrex::Array4<amrex::Real>& B_fx_array = B_fx.array(mfi);
      B_fx_array(x_ind,y_ind,z_ind) = 1;

      return ret;
   }
   // Return e^i, "vector" with 0 in all elements of Bf_y except 1 in one
   // Requires multifab index and spatial indices
   BE basis_vectorB_fy(const amrex::MFIter& mfi, const int x_ind, const int y_ind, const int z_ind) {
      BE ret = copy_dim();
      ret.setVal(0.0);

      amrex::MultiFab& B_fy = ret.getB_fy();
      
      const amrex::Array4<amrex::Real>& B_fy_array = B_fy.array(mfi);
      B_fy_array(x_ind,y_ind,z_ind) = 1;

      return ret;
   }
   // Return e^i, "vector" with 0 in all elements of Bf_z except 1 in one
   // Requires multifab index and spatial indices
   BE basis_vectorB_fz(const amrex::MFIter& mfi, const int x_ind, const int y_ind, const int z_ind) {
      BE ret = copy_dim();
      ret.setVal(0.0);

      amrex::MultiFab& B_fz = ret.getB_fz();
      
      const amrex::Array4<amrex::Real>& B_fz_array = B_fz.array(mfi);
      B_fz_array(x_ind,y_ind,z_ind) = 1;

      return ret;
   }
   // Return e^i, "vector" with 0 in all elements of E_n except 1 in one
   // Requires multifab index and spatial indices
   BE basis_vectorE_n(const amrex::MFIter& mfi, const int x_ind, const int y_ind, const int z_ind, const int n_ind) {
      BE ret = copy_dim();
      ret.setVal(0.0);
      
      amrex::MultiFab& E_n = ret.getE_n();
      
      const amrex::Array4<amrex::Real>& E_n_array = E_n.array(mfi);
      E_n_array(x_ind,y_ind,z_ind,n_ind) = 1;

      return ret;
   }

   void view(int ind);
};

// Generic GMRES linear operator base class; all methods are implemented except for apply(), precond() defaults to identity and can be overriden
// The "vector" is a class BE consisting of MultiFabs of B and E, and ahandful of class methods for norms etc.
// They cannot be combined into a single MultiFab as they do not share the same grid
class linop_base {
protected:
   // BoxArray here has no ghost cells
   amrex::BoxArray m_ba;
   amrex::DistributionMapping m_dm;
   int m_nghost;
   amrex::GpuArray<amrex::Real,3> m_dx;
   amrex::Real m_dt;
   amrex::Real m_theta;
   amrex::Real m_phi;
   amrex::Real m_dV_inv;
   amrex::Periodicity m_period;
   const std::vector<Population>& m_pop_list;
   std::vector<myPContainer>& m_pContainer_list;
   amrex::MultiFab* m_temp_j;
public:
   using RT = amrex::Real;
   
   linop_base(const amrex::BoxArray& ba, const amrex::DistributionMapping& dm,
         const int nghost, const amrex::GpuArray<RT,3>& dx, const RT dt,
         const RT theta, const RT phi, const amrex::Periodicity& period,
         const std::vector<Population>& pop_list,
         std::vector<myPContainer>& pContainer_list,
         amrex::MultiFab* temp_j) :
      m_ba(convert(ba,AMReXConst::btype_c)),
      m_dm(dm),
      m_nghost(nghost),
      m_dx(dx),
      m_dt(dt),
      m_theta(theta),
      m_phi(phi),
      m_dV_inv(1/math::product(dx)),
      m_period(period),
      m_pop_list(pop_list),
      m_pContainer_list(pContainer_list),
      m_temp_j(temp_j)
   {}
      virtual ~linop_base() = default;
   
   linop_base(const linop_base&) = delete;
   linop_base& operator=(const linop_base&) = delete;

   linop_base(linop_base&&) = default;
   linop_base& operator=(linop_base&&) = default;

   // Getters
   amrex::BoxArray getBoxArray() { return m_ba; }
   amrex::DistributionMapping getDistributionMapping() { return m_dm; }
   int getNGhost() { return m_nghost; }
   amrex::GpuArray<RT,3> getDx() { return m_dx; }
   RT getDt() { return m_dt; }
   RT getTheta() { return m_theta; }
   RT getPhi() { return m_phi; }
   
   // Setters
   void setBoxArray(const amrex::BoxArray& ba) {
      m_ba = convert(ba,AMReXConst::btype_c);
   }
   void setDistributionMapping(const amrex::DistributionMapping& dm) {
      m_dm = dm;
   }
   void setNGhost(int nghost) {
      m_nghost = nghost;
   }
   void setDx(const amrex::GpuArray<RT,3>& dx) {
      m_dx = dx;
      m_dV_inv = 1/math::product(dx);
   }
   void setDt(RT dt) {
      m_dt = dt;
   }
   void setTheta(RT theta) {
      m_theta = theta;
   }
   void setPhi(RT phi) {
      m_phi = phi;
   }
   
   // Actual operator matrix product, i.e. x input, Ax output
   // Must be given in derived classes
   virtual void apply(BE& Ax, const BE& x) = 0;
   
   // Assign lhs = rhs
   static void assign(BE& lhs, const BE& rhs) {
      BE::Copy(lhs,rhs,0);
      // lhs.apply_BCs();
   }
   
   // Dot product of v1 and v2
   static RT dotProduct(const BE& v1, const BE& v2) {
      return BE::dotProduct(v1,v2,0);
   }
   
   // lhs += a*rhs
   static void increment(BE& lhs, const BE& rhs, RT a) {
      // amrex::Real before = BE::dotProduct(lhs, lhs);
      BE::Saxpy(lhs,rhs,0,a);
      // amrex::Real after = BE::dotProduct(lhs, lhs);
      
      // amrex::Print() << "increment coefficient = " << a
      //                << ", norm2 before = " << before
      //                << ", norm2 after = " << after << "\n";
      
      // lhs.apply_BCs();
   }
   
   // lhs = a*rhs_a + b*rhs_b
   static void linComb(BE& lhs, RT a, const BE& rhs_a, RT b, const BE& rhs_b) {
      BE::linComb(lhs,a,rhs_a,b,rhs_b,0);
      // lhs.apply_BCs();
   }

   // Apply right preconditioning, i.e. solve P(lhs) = rhs for preconditioning P
   // P should be an approximation for A
   // base class here uses identity; can be overriden
   virtual void precond(BE& lhs, const BE& rhs) {
      lhs = makeVecLHS();

      BE::Copy(lhs,rhs,0);

      lhs.apply_BCs();
   }
   
   // Return new vector suitable for rhs of Ax = b (i.e. b)
   BE makeVecRHS() { return BE(m_ba,m_dm,0,m_period); }
   
   // Return new vector suitable for lhs of Ax = b (i.e. x)
   BE makeVecLHS() { return BE(m_ba,m_dm,m_nghost,m_period); }
   
   // 2-norm of v
   static RT norm2(const BE& v) { return v.norm2(); }
   
   // Multiply vector v by factor fac
   static void scale(BE& v, RT fac) { v.mult(fac); }
   
   // Set vector to zero
   static void setToZero(BE& v) { v.setVal(0.0); }
};

// Current-free GMRES linear operator class
#if USE_CURLB_MATRIX || USE_CURLE_MATRIX
template <
#if USE_CURLB_MATRIX
   typename T,
#endif
#if USE_CURLE_MATRIX
   typename U,
#endif
   >
#endif
class linop_noCurrent : public linop_base {
private:
#if USE_CURLB_MATRIX
   std::array<amrex::LayoutData<T>,3>& m_matA_B2E; // magnetic effect on electric (curl B), each component of B input is separated into different matrices - only changes when BoxArray changes
#endif
#if USE_CURLE_MATRIX
   std::array<amrex::LayoutData<U>,3>& m_matA_E2B; // electric effect on magnetic (curl E), each component of B output is separated into different matrices - only changes when BoxArray changes
#endif
public:
   using RT = amrex::Real;
   
   linop_noCurrent(const amrex::BoxArray& ba, const amrex::DistributionMapping& dm, const int nghost, const amrex::GpuArray<RT,3>& dx, const RT dt, const RT theta, const RT phi, const amrex::Periodicity& period,
#if USE_CURLB_MATRIX
         std::array<amrex::LayoutData<T>,3>& matA_B2E,
#endif
#if USE_CURLE_MATRIX
         std::array<amrex::LayoutData<U>,3>& matA_E2B,
#endif
         const std::vector<Population>& pop_list, std::vector<myPContainer>& pContainer_list, amrex::MultiFab* temp_j) :
      linop_base(ba, dm, nghost, dx, dt, theta, phi, period, pop_list, pContainer_list, temp_j)
#if USE_CURLB_MATRIX
      , m_matA_B2E(matA_B2E)
#endif
#if USE_CURLE_MATRIX
      , m_matA_E2B(matA_E2B)
#endif
   {}

   // Actual operator matrix product, i.e. x input, Ax output
   void apply(BE& Ax, const BE& x) {
      BL_PROFILE("gmres_precond_apply()");

      // BE& x_tmp = const_cast<BE&>(x);
      BE x_tmp = makeVecLHS();
      assign(x_tmp,x);
      
      x_tmp.apply_BCs();
      
      // amrex::Print() << std::endl;
      // view_MultiFab(x_tmp.getB_fx_const());
      
      // Ax is reset to match x_tmp (except ghost cells)
      BE::Copy(Ax,x_tmp,0);
      
      // Each operator - curl B, curl E, current - can be applied as matrix or direct operator
      // For direct operator, provide nullptr to linop construction
      
      BL_PROFILE_VAR("apply_matrix_B2E()",TIMER_curl_Bf);
#if USE_CURLE_MATRIX
      BE::apply_matrix_B2E(Ax, x_tmp, *m_matA_B2E, -m_dt*m_theta*math::square(PhysConst::c));
#else
      curl_f2n(Ax.getE_n(), x_tmp.getB_fx_const(), x_tmp.getB_fy_const(), x_tmp.getB_fz_const(), m_dx, -m_dt*m_theta*math::square(PhysConst::c));
#endif
      BL_PROFILE_VAR_STOP(TIMER_curl_Bf);
   
      BL_PROFILE_VAR("apply_matrix_E2B()",TIMER_curl_En);
#if USE_CURLB_MATRIX
      BE::apply_matrix_E2B(Ax, x_tmp, *m_matA_E2B, m_dt*m_theta);
#else
      curl_n2f(Ax.getB_fx(), Ax.getB_fy(), Ax.getB_fz(), x_tmp.getE_n_const(), m_dx, m_dt*m_theta);
#endif
      BL_PROFILE_VAR_STOP(TIMER_curl_En);
   }
};

// Main GMRES linear operator class
#if USE_CURLB_MATRIX || USE_CURLE_MATRIX || USE_CURRENT_MATRIX
template <
#if USE_CURLB_MATRIX
   typename T,
#endif
#if USE_CURLE_MATRIX
   typename U,
#endif
#if USE_CURRENT_MATRIX
   typename V
#endif
   >
#endif
class linop : public linop_base {
private:
#if USE_CURLB_MATRIX
   const std::array<amrex::LayoutData<T>,3>& m_matA_B2E; // magnetic effect on electric (curl B), each component of B input is separated into different matrices - only changes when BoxArray changes
#endif
#if USE_CURLE_MATRIX
   const std::array<amrex::LayoutData<U>,3>& m_matA_E2B; // electric effect on magnetic (curl E), each component of B output is separated into different matrices - only changes when BoxArray changes
#endif
#if USE_CURRENT_MATRIX
   const amrex::LayoutData<V>& m_matA_E2E; // electric self-interaction (particle current) - changes every time step
#else
   // If not using current matrix, initial B must be stored for correct j_E calculation
   // Not necessary with current matrix as initial B is 'baked-in'
   const amrex::MultiFab& m_B_fx_init;
   const amrex::MultiFab& m_B_fy_init;
   const amrex::MultiFab& m_B_fz_init;
#endif
#if USE_CURRENT_FREE_PRECOND
   amrex::GMRES<BE,linop_noCurrent
   #if USE_CURLB_MATRIX || USE_CURLE_MATRIX
          <
      #if USE_CURLB_MATRIX
         T,
      #endif
      #if USE_CURLE_MATRIX
         U,
      #endif
         >
   #endif
         >& m_gmres_precond;
   BE& m_b;
   amrex::Real m_precond_rtol;
   amrex::Real m_precond_atol;
#endif
public:
   using RT = amrex::Real;
   
   linop(const amrex::BoxArray& ba, const amrex::DistributionMapping& dm, const int nghost, const amrex::GpuArray<RT,3>& dx, const RT dt, const RT theta, const RT phi, const amrex::Periodicity& period,
#if USE_CURLB_MATRIX
         const std::array<amrex::LayoutData<T>,3>& matA_B2E,
#endif
#if USE_CURLE_MATRIX
         const std::array<amrex::LayoutData<U>,3>& matA_E2B,
#endif
#if USE_CURRENT_MATRIX
         const amrex::LayoutData<V>& matA_E2E,
#else
         const amrex::MultiFab& B_fx_init,
         const amrex::MultiFab& B_fy_init,
         const amrex::MultiFab& B_fz_init,
#endif
#if USE_CURRENT_FREE_PRECOND
         amrex::GMRES<BE,linop_noCurrent
   #if USE_CURLB_MATRIX || USE_CURLE_MATRIX
          <
      #if USE_CURLB_MATRIX
         T,
      #endif
      #if USE_CURLE_MATRIX
         U,
      #endif
         >
   #endif
         >& gmres_precond, BE& b, RT precond_rtol, RT precond_atol,
#endif
         const std::vector<Population>& pop_list, std::vector<myPContainer>& pContainer_list, amrex::MultiFab* temp_j) :
      linop_base(ba, dm, nghost, dx, dt, theta, phi, period, pop_list, pContainer_list, temp_j)
#if USE_CURLB_MATRIX
      , m_matA_B2E(matA_B2E)
#endif
#if USE_CURLE_MATRIX
      , m_matA_E2B(matA_E2B)
#endif
#if USE_CURRENT_MATRIX
      , m_matA_E2E(matA_E2E)
#else
      , m_B_fx_init(B_fx_init)
      , m_B_fy_init(B_fy_init)
      , m_B_fz_init(B_fz_init)
#endif
#if USE_CURRENT_FREE_PRECOND
      , m_gmres_precond(gmres_precond)
      , m_b(b)
      , m_precond_rtol(precond_rtol)
      , m_precond_atol(precond_atol)
#endif
      
   {}
   
   // Actual operator matrix product, i.e. x input, Ax output
   void apply(BE& Ax, const BE& x) {
      BL_PROFILE("gmres_apply()");

      // BE& x_tmp = const_cast<BE&>(x);
      BE x_tmp = makeVecLHS();
      assign(x_tmp,x);
      
      x_tmp.apply_BCs();
      
      // amrex::Print() << std::endl;
      // view_MultiFab(x_tmp.getB_fx_const());
      
      // Ax is reset to match x_tmp (except ghost cells)
      BE::Copy(Ax,x_tmp,0);
      
      // Each operator - curl B, curl E, current - can be applied as matrix or direct operator
      // For direct operator, provide nullptr to linop construction
      
      BL_PROFILE_VAR("apply_matrix_B2E()",TIMER_curl_Bf);
#if USE_CURLE_MATRIX
      BE::apply_matrix_B2E(Ax, x_tmp, *m_matA_B2E, -m_dt*m_theta*math::square(PhysConst::c));
#else
      curl_f2n(Ax.getE_n(), x_tmp.getB_fx_const(), x_tmp.getB_fy_const(), x_tmp.getB_fz_const(), m_dx, -m_dt*m_theta*math::square(PhysConst::c));
#endif
      BL_PROFILE_VAR_STOP(TIMER_curl_Bf);
   
      BL_PROFILE_VAR("apply_matrix_E2B()",TIMER_curl_En);
#if USE_CURLB_MATRIX
      BE::apply_matrix_E2B(Ax, x_tmp, *m_matA_E2B, m_dt*m_theta);
#else
      curl_n2f(Ax.getB_fx(), Ax.getB_fy(), Ax.getB_fz(), x_tmp.getE_n_const(), m_dx, m_dt*m_theta);
#endif
      BL_PROFILE_VAR_STOP(TIMER_curl_En);   
      
      BL_PROFILE_VAR("gmres_current",TIMER_current);
#if USE_CURRENT_MATRIX
      BE::apply_matrix_E2E(Ax, x_tmp, *m_matA_E2E, m_dt*m_theta/PhysConst::eps0);
#else
      // amrex::Print() << "j_E_{n+1}: " << std::endl;
      compute_j_E_all(Ax.getE_n(), *m_temp_j, m_dt, m_phi, m_B_fx_init, m_B_fy_init, m_B_fz_init, x_tmp.getE_n_const(), m_pContainer_list, m_pop_list, m_dt*m_theta/PhysConst::eps0);
#endif
      // Ax.apply_BCs();
      // amrex::Print() << "E_{n+1}: " << std::endl;
      // view_MultiFab(x_tmp.getE_n_const(), -1);
      
      // amrex::Print() << "Current due to E_{n+1} + E_{n+1}: " << std::endl;
      // amrex::Print() << "B_fx:" << std::endl;
      // view_MultiFab(Ax.getB_fx_const(), -1);
      // amrex::Print() << "B_fy:" << std::endl;
      // view_MultiFab(Ax.getB_fy_const(), -1);
      // amrex::Print() << "B_fz:" << std::endl;
      // view_MultiFab(Ax.getB_fz_const(), -1);
      // amrex::Print() << "E_n:" << std::endl;
      // view_MultiFab(Ax.getE_n_const(), -1);
      
      BL_PROFILE_VAR_STOP(TIMER_current);
   }
   
   // Apply right preconditioning, i.e. solve P(lhs) = rhs for preconditioning P
   // P should be an approximation for A
   // for now we use identity, could use A without particles
   // or trace of A (easy to invert)
   void precond(BE& lhs, const BE& rhs) {
      lhs = makeVecLHS();
      
      BE::Copy(lhs,rhs,0);

#if USE_CURRENT_FREE_PRECOND
      amrex::Print() << "Solving current-free preconditioning system" << std::endl;
      // amrex::Print() << "rhs_Bfx: " << std::endl;
      // view_MultiFab(rhs.getB_fx_const(), -1);
      // amrex::Print() << "rhs_Bfy: " << std::endl;
      // view_MultiFab(rhs.getB_fy_const(), -1);
      // amrex::Print() << "rhs_Bfz: " << std::endl;
      // view_MultiFab(rhs.getB_fz_const(), -1);
      // amrex::Print() << "rhs_En:  " << std::endl;
      // view_MultiFab(rhs.getE_n_const(), -1);
      
      m_gmres_precond.solve(lhs, rhs, m_precond_rtol, m_precond_atol);

      lhs.apply_BCs();
      
      // amrex::Print() << "lhs_Bfx: " << std::endl;
      // view_MultiFab(lhs.getB_fx_const(), -1);
      // amrex::Print() << "lhs_Bfy: " << std::endl;
      // view_MultiFab(lhs.getB_fy_const(), -1);
      // amrex::Print() << "lhs_Bfz: " << std::endl;
      // view_MultiFab(lhs.getB_fz_const(), -1);
      // amrex::Print() << "lhs_En:  " << std::endl;
      // view_MultiFab(lhs.getE_n_const(), -1);
#endif
      
   }
};

// Compute the matrix representation of a linear operator
matrix<amrex::Real> get_operator_matrix(linop_base& linear_operator);

// Advance B and E fields by solving gmres system using matrices
// all three can be freely chosen as sparse or not
#if USE_CURLB_MATRIX || USE_CURLE_MATRIX || USE_CURRENT_MATRIX
template <
#if USE_CURLB_MATRIX
   typename T,
#endif
#if USE_CURLE_MATRIX
   typename U,
#endif
#if USE_CURRENT_MATRIX
   typename V
#endif
   >
#endif
inline void gmres_step(BE& x, const amrex::MultiFab& jHat, amrex::MultiFab& temp_j, std::vector<Population>& pop_list, std::vector<myPContainer>& pContainer_list,
#if USE_CURLB_MATRIX
   const std::array<amrex::LayoutData<T>,3>& matA_B2E,
#endif
#if USE_CURLE_MATRIX
   const std::array<amrex::LayoutData<U>,3>& matA_E2B,
#endif
#if USE_CURRENT_MATRIX
   const amrex::LayoutData<V>& matA_E2E,
#else
   const amrex::MultiFab& B_fx_init,
   const amrex::MultiFab& B_fy_init,
   const amrex::MultiFab& B_fz_init,
#endif
   const amrex::GpuArray<amrex::Real,3>& dx, const amrex::Real dt, const amrex::Real theta, const amrex::Real phi, const amrex::Real rtol, const amrex::Real atol,
#if USE_CURRENT_FREE_PRECOND
   const amrex::Real rtol_precond,
   const amrex::Real atol_precond,
#endif
   const int verbosity = 0, const int max_gmres = 2000) {
   BL_PROFILE("gmres_step()");
   
   // To prevent reallocation every step, state vector b is pre-allocated static
   static BE
      b = x.copy_dim(0);
   
   // Ax.setVal(0.0);
   b.setVal(0.0);
   
   // rhs; first includes initial B and E so copy x without ghost cells
   BE::Copy(b, x, 0);
   
   // Calculate curls of initial state and add to b
   curl_n2f(b.getB_fx(), b.getB_fy(), b.getB_fz(), x.getE_n_const(), dx, -dt*(1-theta));
   curl_f2n(b.getE_n(), x.getB_fx_const(), x.getB_fy_const(), x.getB_fz_const(), dx, math::square(PhysConst::c)*dt*(1-theta));

   // amrex::Print() << "b_En: " << std::endl;
   // view_MultiFab(b.getE_n());
   
   BE::Saxpy_En(b, jHat, -dt/PhysConst::eps0);

   // amrex::Print() << "b_Bfx: " << std::endl;
   // view_MultiFab(b.getB_fx_const(), -1);
   // amrex::Print() << "b_Bfy: " << std::endl;
   // view_MultiFab(b.getB_fy_const(), -1);
   // amrex::Print() << "b_Bfz: " << std::endl;
   // view_MultiFab(b.getB_fz_const(), -1);
   // amrex::Print() << "b_En:  " << std::endl;
   // view_MultiFab(b.getE_n_const(), -1);

#if USE_CURRENT_FREE_PRECOND
   linop_noCurrent
#if USE_CURLB_MATRIX || USE_CURLE_MATRIX
      <
   #if USE_CURLB_MATRIX
      T,
   #endif
   #if USE_CURLE_MATRIX
      U,
   #endif
   #if USE_CURRENT_MATRIX
      V
   #endif
      >
#endif
      precond_operator(x.getBoxArray(), x.getDistributionMap(), x.nghost(), dx, dt, theta, phi, x.getPeriod(),
#if USE_CURLB_MATRIX
                       matA_B2E,
#endif
#if USE_CURLE_MATRIX
                       matA_E2B,
#endif
                       pop_list, pContainer_list, &temp_j);

   amrex::GMRES<BE,linop_noCurrent
#if USE_CURLB_MATRIX || USE_CURLE_MATRIX
                <
   #if USE_CURLB_MATRIX
                   T,
   #endif
   #if USE_CURLE_MATRIX
                   U,
   #endif
                >
#endif
               > gmres_precond_solver;
   
   gmres_precond_solver.define(precond_operator);
   gmres_precond_solver.setVerbose(1);
   gmres_precond_solver.setMaxIters(max_gmres);
   // gmres_precond_solver.setRestartLength(1);
   gmres_precond_solver.setInitialGuessNonzero(true);
#endif
   linop
#if USE_CURLB_MATRIX || USE_CURLE_MATRIX || USE_CURRENT_MATRIX
      <
   #if USE_CURLB_MATRIX
      T,
   #endif
   #if USE_CURLE_MATRIX
      U,
   #endif
   #if USE_CURRENT_MATRIX
      V
   #endif
      >
#endif
      gmres_operator(x.getBoxArray(), x.getDistributionMap(), x.nghost(), dx, dt, theta, phi, x.getPeriod(),
#if USE_CURLB_MATRIX
                     matA_B2E,
#endif
#if USE_CURLE_MATRIX
                     matA_E2B,
#endif
#if USE_CURRENT_MATRIX
                     matA_E2E,
#else
                     B_fx_init,
                     B_fy_init,
                     B_fz_init,
#endif
#if USE_CURRENT_FREE_PRECOND
                     gmres_precond_solver, b, rtol_precond, atol_precond,
#endif
                     pop_list, pContainer_list, &temp_j);
   
   amrex::GMRES<BE,linop
#if USE_CURLB_MATRIX || USE_CURLE_MATRIX || USE_CURRENT_MATRIX
         <
   #if USE_CURLB_MATRIX
         T,
   #endif
   #if USE_CURLE_MATRIX
         U,
   #endif
   #if USE_CURRENT_MATRIX
         V
   #endif
         >
#endif
          > gmres_solver;
   
   // amrex::Print() << "E_n: ";
   // view_MultiFab(x.getE_n_const());
   
   gmres_solver.define(gmres_operator);
   gmres_solver.setVerbose(verbosity);
   gmres_solver.setMaxIters(max_gmres);
   // gmres_solver.setRestartLength(1);
   gmres_solver.setInitialGuessNonzero(true);
#if USE_CURRENT_FREE_PRECOND
   gmres_solver.setFlexible(true);
#endif
   amrex::Print() << "GMRES: Solver start" << std::endl;
   gmres_solver.solve(x, b, rtol, atol);
   
   BE
      x_tmp = gmres_operator.makeVecLHS(),
      Ax = gmres_operator.makeVecRHS(),
      res = gmres_operator.makeVecRHS();

   gmres_operator.assign(x_tmp, x);
   gmres_operator.apply(Ax, x_tmp);
   gmres_operator.linComb(res, 1.0, b, -1.0, Ax);

   // amrex::Print() << "Inter. res:     " << gmres_operator.norm2(res) << std::endl;
   
   // gmres_solver.solve(x, b, rtol, atol);

   // matrix<amrex::Real> mat = get_operator_matrix(gmres_operator);
   
   // for (size_t row_ind = 0; row_ind < mat.get_nrows(); ++row_ind) {
   //    for (size_t col_ind = 0; col_ind < mat.get_ncols(); ++col_ind) {
   //       amrex::Print() << mat(row_ind,col_ind) << ", ";
   //    }
   //    amrex::Print() << std::endl;
   // }
   
   x.apply_BCs();
   
   // amrex::Print() << "Final Bx_{n+1}: ";
   // view_MultiFab(x.getB_fx_const(),-1);
   // amrex::Print() << "Final By_{n+1}: ";
   // view_MultiFab(x.getB_fy_const(),-1);
   // amrex::Print() << "Final Bz_{n+1}: ";
   // view_MultiFab(x.getB_fz_const(),-1);
   // amrex::Print() << "Final E_{n+1}:  ";
   // view_MultiFab(x.getE_n_const(),-1);

   // BE
   x_tmp = gmres_operator.makeVecLHS();
   Ax = gmres_operator.makeVecRHS();
   res = gmres_operator.makeVecRHS();

   gmres_operator.assign(x_tmp, x);
   gmres_operator.apply(Ax, x_tmp);
   gmres_operator.linComb(res, 1.0, b, -1.0, Ax);
   
   // amrex::Print() << "Final Ax Bx:    ";
   // view_MultiFab(Ax.getB_fx_const());
   // amrex::Print() << "Final Ax By:    ";
   // view_MultiFab(Ax.getB_fy_const());
   // amrex::Print() << "Final Ax Bz:    ";
   // view_MultiFab(Ax.getB_fz_const());
   // amrex::Print() << "Final Ax E:     ";
   // view_MultiFab(Ax.getE_n_const());

   // amrex::Print() << "b-Vector Bx:    ";
   // view_MultiFab(b.getB_fx_const());
   // amrex::Print() << "b-Vector By:    ";
   // view_MultiFab(b.getB_fy_const());
   // amrex::Print() << "b-Vector Bz:    ";
   // view_MultiFab(b.getB_fz_const());
   // amrex::Print() << "b-Vector E:     ";
   // view_MultiFab(b.getE_n_const());

   // amrex::Print() << "Final res Bx:   ";
   // view_MultiFab(res.getB_fx_const());
   // amrex::Print() << "Final res By:   ";
   // view_MultiFab(res.getB_fy_const());
   // amrex::Print() << "Final res Bz:   ";
   // view_MultiFab(res.getB_fz_const());
   // amrex::Print() << "Final res E:    ";
   // view_MultiFab(res.getE_n_const());
   amrex::Print() << "Final res:      " << gmres_operator.norm2(res) << std::endl;
   
   int gmres_status = gmres_solver.getStatus();
   
   if (gmres_status > 0) {
      amrex::Print() << std::endl << "GMRES failed to converge!" << std::endl
                     << "Iteration count: " << gmres_solver.getNumIters() << std::endl
                     << "Residual norm: " << gmres_solver.getResidualNorm() << std::endl << std::endl;
   } else {
      amrex::Print() << "GMRES Iteration count: " << gmres_solver.getNumIters() << std::endl
                     << "Residual norm: " << gmres_solver.getResidualNorm() << std::endl << std::endl;
   }
}

void get_curl_f2n_operator(matrix<amrex::Real>& curl_x, matrix<amrex::Real>& curl_y, matrix<amrex::Real>& curl_z, const amrex::Box& bx, const int nghost, const amrex::GpuArray<amrex::Real,3>& dx);
                           
inline void get_curl_f2n_operator(std::array<matrix<amrex::Real>,3>& curl, const amrex::Box& bx, const int nghost, const amrex::GpuArray<amrex::Real,3>& dx) {
   get_curl_f2n_operator(curl[0], curl[1], curl[2], bx, nghost, dx);
}

inline std::array<matrix<amrex::Real>,3> get_curl_f2n_operator(const amrex::Box& bx, const int nghost, const amrex::GpuArray<amrex::Real,3>& dx) {
   const amrex::Box&
      bx_fx = grow(convert(bx,AMReXConst::btype_fx), nghost),
      bx_fy = grow(convert(bx,AMReXConst::btype_fy), nghost),
      bx_fz = grow(convert(bx,AMReXConst::btype_fz), nghost),
      bx_n = convert(bx,AMReXConst::btype_n);
   
   const amrex::IntVect
      len_fx = bx_fx.length(),
      len_fy = bx_fy.length(),
      len_fz = bx_fz.length(),
      len_n = bx_n.length();
   
   const int
      total_fx = math::product(len_fx),
      total_fy = math::product(len_fy),
      total_fz = math::product(len_fz),
      total_n = math::product(len_n);
   
   std::array<matrix<amrex::Real>,3> ret = {
      matrix<amrex::Real>(3*total_n, total_fx, 0.0),
      matrix<amrex::Real>(3*total_n, total_fy, 0.0),
      matrix<amrex::Real>(3*total_n, total_fz, 0.0)
   };
   
   get_curl_f2n_operator(ret, bx, nghost, dx);
   
   return ret;
}

void get_curl_n2f_operator(matrix<amrex::Real>& curl_x, matrix<amrex::Real>& curl_y, matrix<amrex::Real>& curl_z, const amrex::Box& bx, const int nghost, const amrex::GpuArray<amrex::Real,3>& dx);

inline void get_curl_n2f_operator(std::array<matrix<amrex::Real>,3>& curl, const amrex::Box& bx, const int nghost, const amrex::GpuArray<amrex::Real,3>& dx) {
   get_curl_n2f_operator(curl[0], curl[1], curl[2], bx, nghost, dx);
}

inline std::array<matrix<amrex::Real>,3> get_curl_n2f_operator(const amrex::Box& bx, const int nghost, const amrex::GpuArray<amrex::Real,3>& dx) {
   const amrex::Box&
      bx_fx = convert(bx,AMReXConst::btype_fx),
      bx_fy = convert(bx,AMReXConst::btype_fy),
      bx_fz = convert(bx,AMReXConst::btype_fz),
      bx_n = grow(convert(bx,AMReXConst::btype_n), nghost);
   
   const amrex::IntVect
      len_fx = bx_fx.length(),
      len_fy = bx_fy.length(),
      len_fz = bx_fz.length(),
      len_n = bx_n.length();
   
   const int
      total_fx = math::product(len_fx),
      total_fy = math::product(len_fy),
      total_fz = math::product(len_fz),
      total_n = math::product(len_n);
   
   std::array<matrix<amrex::Real>,3> ret = {
      matrix<amrex::Real>(total_fx, 3*total_n, 0.0),
      matrix<amrex::Real>(total_fy, 3*total_n, 0.0),
      matrix<amrex::Real>(total_fz, 3*total_n, 0.0)
   };
   
   get_curl_n2f_operator(ret, bx, nghost, dx);
   
   return ret;
}

void get_curl_f2n_operator(sp_matrix<amrex::Real>& curl_x, sp_matrix<amrex::Real>& curl_y, sp_matrix<amrex::Real>& curl_z, const amrex::Box& bx, const int nghost, const amrex::GpuArray<amrex::Real,3>& dx);

inline void get_curl_f2n_operator(std::array<sp_matrix<amrex::Real>,3>& curl, const amrex::Box& bx, const int nghost, const amrex::GpuArray<amrex::Real,3>& dx) {
   get_curl_f2n_operator(curl[0], curl[1], curl[2], bx, nghost, dx);
}

void get_curl_n2f_operator(sp_matrix<amrex::Real>& curl_x, sp_matrix<amrex::Real>& curl_y, sp_matrix<amrex::Real>& curl_z, const amrex::Box& bx, const int nghost, const amrex::GpuArray<amrex::Real,3>& dx);

inline void get_curl_n2f_operator(std::array<sp_matrix<amrex::Real>,3>& curl, const amrex::Box& bx, const int nghost, const amrex::GpuArray<amrex::Real,3>& dx) {
   get_curl_n2f_operator(curl[0], curl[1], curl[2], bx, nghost, dx);
}

// Compute curl f2n operator for entire BoxArray
template <typename T>
void get_curl_f2n_operator_ba(std::array<amrex::LayoutData<T>,3>& matA_f2n, const int nghost, const amrex::GpuArray<amrex::Real,3>& dx, const amrex::BoxArray& ba, const amrex::DistributionMapping& dm) {
   for (amrex::MFIter mfi(ba,dm); mfi.isValid(); ++mfi) {
      const amrex::Box&
         bx_n = mfi.tilebox(AMReXConst::btype_n),
         bx_fx_ghost = grow(convert(bx_n,AMReXConst::btype_fx), nghost),
         bx_fy_ghost = grow(convert(bx_n,AMReXConst::btype_fy), nghost),
         bx_fz_ghost = grow(convert(bx_n,AMReXConst::btype_fz), nghost);
      
      const amrex::IntVect
         len_n = bx_n.length(),
         len_fx_ghost = bx_fx_ghost.length(),
         len_fy_ghost = bx_fy_ghost.length(),
         len_fz_ghost = bx_fz_ghost.length();
   
      const int
         total_n = math::product(len_n),
         total_fx_ghost = math::product(len_fx_ghost),
         total_fy_ghost = math::product(len_fy_ghost),
         total_fz_ghost = math::product(len_fz_ghost);

      // Conditional compilation of normal vs. sparse matrix construction
      if constexpr (std::is_same<T, matrix<amrex::Real>>::value) {
         matA_f2n[0][mfi] = matrix<amrex::Real>(3*total_n, total_fx_ghost, 0.0);
         matA_f2n[1][mfi] = matrix<amrex::Real>(3*total_n, total_fy_ghost, 0.0);
         matA_f2n[2][mfi] = matrix<amrex::Real>(3*total_n, total_fz_ghost, 0.0);
      } else {
         // Each row of each sub-matrix has 4 non-zero elements
         constexpr int elems_per_row = 4;

         // Note that the number of entries is doubled as for each component of B, 2 components of E are non-zero
         matA_f2n[0][mfi] = sp_matrix<amrex::Real>(2*elems_per_row*total_n, 3*total_n, total_fx_ghost);
         matA_f2n[1][mfi] = sp_matrix<amrex::Real>(2*elems_per_row*total_n, 3*total_n, total_fy_ghost);
         matA_f2n[2][mfi] = sp_matrix<amrex::Real>(2*elems_per_row*total_n, 3*total_n, total_fz_ghost);
      }
      
      get_curl_f2n_operator(matA_f2n[0][mfi], matA_f2n[1][mfi], matA_f2n[2][mfi], bx_n, nghost, dx);
   }
}

// Compute curl n2f operator for entire BoxArray
template <typename U>
void get_curl_n2f_operator_ba(std::array<amrex::LayoutData<U>,3>& matA_n2f, const int nghost, const amrex::GpuArray<amrex::Real,3>& dx, const amrex::BoxArray& ba, const amrex::DistributionMapping& dm) {
   for (amrex::MFIter mfi(ba,dm); mfi.isValid(); ++mfi) {
      const amrex::Box&
         bx_fx = mfi.tilebox(AMReXConst::btype_fx),
         bx_fy = convert(bx_fx,AMReXConst::btype_fy),
         bx_fz = convert(bx_fx,AMReXConst::btype_fz),
         bx_n_ghost = grow(convert(bx_fx,AMReXConst::btype_n), nghost);
      
      const amrex::IntVect
         len_fx = bx_fx.length(),
         len_fy = bx_fy.length(),
         len_fz = bx_fz.length(),
         len_n_ghost = bx_n_ghost.length();
   
      const int
         total_fx = math::product(len_fx),
         total_fy = math::product(len_fy),
         total_fz = math::product(len_fz),
         total_n_ghost = math::product(len_n_ghost);

      // Conditional compilation of normal vs. sparse matrix construction
      if constexpr (std::is_same<U, matrix<amrex::Real>>::value) {
         matA_n2f[0][mfi] = matrix<amrex::Real>(total_fx, 3*total_n_ghost, 0.0);
         matA_n2f[1][mfi] = matrix<amrex::Real>(total_fy, 3*total_n_ghost, 0.0);
         matA_n2f[2][mfi] = matrix<amrex::Real>(total_fz, 3*total_n_ghost, 0.0);
      } else {
         // Each row of each sub-matrix has 8 non-zero elements
         constexpr int elems_per_row = 8;
         
         matA_n2f[0][mfi] = sp_matrix<amrex::Real>(elems_per_row*total_fx, total_fx, 3*total_n_ghost);
         matA_n2f[1][mfi] = sp_matrix<amrex::Real>(elems_per_row*total_fy, total_fy, 3*total_n_ghost);
         matA_n2f[2][mfi] = sp_matrix<amrex::Real>(elems_per_row*total_fz, total_fz, 3*total_n_ghost);
      }
      
      get_curl_n2f_operator(matA_n2f[0][mfi], matA_n2f[1][mfi], matA_n2f[2][mfi], bx_fx, nghost, dx);
   }
}

// Apply given matrix to x to give Ax
// This version applies to any x and Ax, not components of a BE vector
// It also applies to any index types for x and Ax
// Note: Data is summed not overwritten
template <typename T>
void apply_matrix(amrex::MultiFab& Ax, const amrex::MultiFab& x, const amrex::LayoutData<T>& matA, const amrex::Real fact = 1) {
   
   for (amrex::MFIter mfi(Ax); mfi.isValid(); ++mfi) {
      const T& matA_mf { matA[mfi] };
      
      amrex::FArrayBox&       Ax_data { Ax[mfi] };
      const amrex::FArrayBox& x_data { x[mfi] };
      
      const amrex::IntVect
         len_Ax = Ax_data.length(),
         len_x = x_data.length();
      
      const size_t
         total_Ax = Ax.nComp()*math::product(len_Ax),
         total_x  =  x.nComp()*math::product(len_x);

#ifdef AMREX_DEBUG
      const std::array<size_t,2> mat_dims = matA.size();

      // Check matrix dimensions match vector dimensions
      assert(total_Ax == mat_dims[0]);
      assert(total_x  == mat_dims[1]);
#endif
      
      std::span<amrex::Real> Ax_span(Ax_data.dataPtr(0), total_Ax);
      const std::span<const amrex::Real> x_span(x_data.dataPtr(0), total_x);
      
      BL_PROFILE_VAR("apply_matrix::mmult_add()", TIMER_mmult_add);
      matA_mf.mmult_add(Ax_span, x_span, fact);
      BL_PROFILE_VAR_STOP(TIMER_mmult_add);
   }
}

#endif
