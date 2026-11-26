/*
GMRES associated methods for aPIC.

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
#include <gmres.h>
#include <constants.h>
#include <operators.h>
#include <particles.h>
#include <math_functions.h>
#include <matrix.h>

#include <AMReX_REAL.H>
#include <AMReX_MultiFab.H>
#include <AMReX_GMRES.H>
#include <AMReX_Reduce.H>

#include <AMReX_Print.H>

#include <vector>

using namespace amrex;

void BE::view(int ind) {
   if (ind >= 0) {
      Print() << "B_fx: ";
      view_MultiFab(this->getB_fx_const(), ind);
      Print() << std::endl;
      
      Print() << "B_fy: ";
      view_MultiFab(this->getB_fy_const(), ind);
      Print() << std::endl;
      
      Print() << "B_fz: ";
      view_MultiFab(this->getB_fz_const(), ind);
      Print() << std::endl;
      
      Print() << "E_n: ";
      view_MultiFab(this->getE_n_const(), ind);
      Print() << std::endl;
   } else {
      Print() << "B_fx:" << std::endl;
      view_MultiFab(this->getB_fx_const(), ind);
      Print() << "B_fy:" << std::endl;
      view_MultiFab(this->getB_fy_const(), ind);
      Print() << "B_fz:" << std::endl;
      view_MultiFab(this->getB_fz_const(), ind);
      Print() << "E_n:" << std::endl;
      view_MultiFab(this->getE_n_const(), ind);
      Print() << std::endl;
   }
}

// Fill column of matrix with BE vector (used only in get_operator_matrix)
static void fillColumn(matrix<Real>& mat, const BE& vect, const int col_ind) {
   const BoxArray& ba = vect.getBoxArray();
   const DistributionMapping& dm = vect.getDistributionMap();

   const iMultiFab& omaskB_fx { vect.getOmaskB_fx_const() };
   const iMultiFab& omaskB_fy { vect.getOmaskB_fy_const() };
   const iMultiFab& omaskB_fz { vect.getOmaskB_fz_const() };
   const iMultiFab& omaskE_n  { vect.getOmaskE_n_const()  };

   const MultiFab& B_fx { vect.getB_fx_const() };
   const MultiFab& B_fy { vect.getB_fy_const() };
   const MultiFab& B_fz { vect.getB_fz_const() };
   const MultiFab& E_n  { vect.getE_n_const()  };
   
   int row_ind = 0;
   
   for (MFIter mfi_row(ba,dm); mfi_row.isValid(); ++mfi_row) {
      const Box&
         bx_fx = mfi_row.tilebox(AMReXConst::btype_fx),
         bx_fy = mfi_row.tilebox(AMReXConst::btype_fy),
         bx_fz = mfi_row.tilebox(AMReXConst::btype_fz),
         bx_n = mfi_row.tilebox(AMReXConst::btype_n);
      const Array4<const int>&
         B_fx_mask_array = omaskB_fx.const_array(mfi_row),
         B_fy_mask_array = omaskB_fy.const_array(mfi_row),
         B_fz_mask_array = omaskB_fz.const_array(mfi_row),
         E_n_mask_array  = omaskE_n.const_array(mfi_row);

      const Array4<const Real>&
         B_fx_array = B_fx.const_array(mfi_row),
         B_fy_array = B_fy.const_array(mfi_row),
         B_fz_array = B_fz.const_array(mfi_row),
         E_n_array = E_n.const_array(mfi_row);
      
      ParallelFor(bx_fx, [&](int ii_row, int jj_row, int kk_row) {
         if (B_fx_mask_array(ii_row,jj_row,kk_row) == 0) { return; }

         mat(row_ind,col_ind) = B_fx_array(ii_row,jj_row,kk_row);
         
         ++row_ind;
      });

      ParallelFor(bx_fy, [&](int ii_row, int jj_row, int kk_row) {
         if (B_fy_mask_array(ii_row,jj_row,kk_row) == 0) { return; }

         mat(row_ind,col_ind) = B_fy_array(ii_row,jj_row,kk_row);
         
         ++row_ind;
      });

      ParallelFor(bx_fz, [&](int ii_row, int jj_row, int kk_row) {
         if (B_fz_mask_array(ii_row,jj_row,kk_row) == 0) { return; }

         mat(row_ind,col_ind) = B_fz_array(ii_row,jj_row,kk_row);
         
         ++row_ind;
      });

      ParallelFor(bx_n, 3, [&](int ii_row, int jj_row, int kk_row, int nn_row) {
         if (E_n_mask_array(ii_row,jj_row,kk_row) == 0) { return; }
         
         mat(row_ind,col_ind) = E_n_array(ii_row,jj_row,kk_row,nn_row);
         
         ++row_ind;
      });
   }
}

// Compute the matrix representation of a linear operator
// Combines all boxes into single large square matrix
// Note that this does not construct the same matrices as used by the matrix operators
// since those act after the application of boundary conditions
matrix<Real> get_operator_matrix(linop_base& linear_operator) {
   const BoxArray& ba = linear_operator.getBoxArray();
   const DistributionMapping& dm = linear_operator.getDistributionMapping();
   
   BE template_vect = linear_operator.makeVecRHS();
   
   // Need to be separate lines for some reason...?
   const iMultiFab& omaskB_fx { template_vect.getOmaskB_fx_const() };
   const iMultiFab& omaskB_fy { template_vect.getOmaskB_fy_const() };
   const iMultiFab& omaskB_fz { template_vect.getOmaskB_fz_const() };
   const iMultiFab& omaskE_n  { template_vect.getOmaskE_n_const()  };
   
   int
      B_fx_size = omaskB_fx.sum(0),
      B_fy_size = omaskB_fy.sum(0),
      B_fz_size = omaskB_fz.sum(0),
      E_n_size = 3*omaskE_n.sum(0),
      
      total_size = B_fx_size + B_fy_size + B_fz_size + E_n_size;
   
   matrix<Real> ret(total_size,total_size);
   
   int col_ind = 0;
   
   for (MFIter mfi_col(ba,dm); mfi_col.isValid(); ++mfi_col) {
      const Box&
         bx_fx = mfi_col.tilebox(AMReXConst::btype_fx),
         bx_fy = mfi_col.tilebox(AMReXConst::btype_fy),
         bx_fz = mfi_col.tilebox(AMReXConst::btype_fz),
         bx_n = mfi_col.tilebox(AMReXConst::btype_n);
      const Array4<const int>&
         B_fx_mask_array = omaskB_fx.const_array(mfi_col),
         B_fy_mask_array = omaskB_fy.const_array(mfi_col),
         B_fz_mask_array = omaskB_fz.const_array(mfi_col),
         E_n_mask_array  = omaskE_n.const_array(mfi_col);

      ParallelFor(bx_fx, [&](int ii_col, int jj_col, int kk_col) {
         if (B_fx_mask_array(ii_col,jj_col,kk_col) == 0) { return; }

         BE x_i = template_vect.basis_vectorB_fx(mfi_col, ii_col, jj_col, kk_col);

         BE Ax_i = linear_operator.makeVecRHS();
         linear_operator.apply(Ax_i, x_i);

         fillColumn(ret, Ax_i, col_ind);

         ++col_ind;
      });

      ParallelFor(bx_fy, [&](int ii_col, int jj_col, int kk_col) {
         if (B_fy_mask_array(ii_col,jj_col,kk_col) == 0) { return; }

         BE x_i = template_vect.basis_vectorB_fy(mfi_col, ii_col, jj_col, kk_col);

         BE Ax_i = linear_operator.makeVecRHS();
         linear_operator.apply(Ax_i, x_i);

         fillColumn(ret, Ax_i, col_ind);

         ++col_ind;
      });

      ParallelFor(bx_fz, [&](int ii_col, int jj_col, int kk_col) {
         if (B_fz_mask_array(ii_col,jj_col,kk_col) == 0) { return; }

         BE x_i = template_vect.basis_vectorB_fz(mfi_col, ii_col, jj_col, kk_col);

         BE Ax_i = linear_operator.makeVecRHS();
         linear_operator.apply(Ax_i, x_i);

         fillColumn(ret, Ax_i, col_ind);

         ++col_ind;
      });

      ParallelFor(bx_n, 3, [&](int ii_col, int jj_col, int kk_col, int nn_col) {
         if (E_n_mask_array(ii_col,jj_col,kk_col) == 0) { return; }

         BE x_i = template_vect.basis_vectorE_n(mfi_col, ii_col, jj_col, kk_col, nn_col);

         BE Ax_i = linear_operator.makeVecRHS();
         linear_operator.apply(Ax_i, x_i);
         
         fillColumn(ret, Ax_i, col_ind);
         
         Print() << "Ax_" << ii_col << "," << nn_col << ": " << std::endl;
         Ax_i.view(-1);
         
         ++col_ind;
      });
   }
   
   return ret;
}

// Compute the curl operator for a given box from faces to nodes
// This function only needs to be computed once per box so speed is not that important
// This function returns three separate matrices for the three components of B_f in the input x of Ax
// NB: The box passed should not contain ghost cells
void get_curl_f2n_operator(matrix<Real>& curl_x, matrix<Real>& curl_y, matrix<Real>& curl_z, const Box& bx, const int nghost, const GpuArray<Real,3>& dx) {
   const Real
      grad_x = 1/(2*dx[0]),
      grad_y = 1/(2*dx[1]),
      grad_z = 1/(2*dx[2]);
   
   const Box&
      bx_fx = grow(convert(bx,AMReXConst::btype_fx), nghost),
      bx_fy = grow(convert(bx,AMReXConst::btype_fy), nghost),
      bx_fz = grow(convert(bx,AMReXConst::btype_fz), nghost),
      bx_n = convert(bx,AMReXConst::btype_n);
   
   const IntVect
      len_fx = bx_fx.length(),
      len_fy = bx_fy.length(),
      len_fz = bx_fz.length(),
      len_n = bx_n.length();
   
   const int total_n = math::product(len_n);

   const IntVect base_index { bx_n.smallEnd() };
   
   ParallelFor(bx_n, [&](int ii, int jj, int kk) {
      // Coords of node and adjacent faces
      const IntVect
         cell_000 = IntVect(ii, jj, kk) - base_index,
         cell_100 = cell_000 - IntVect(1,0,0),
         cell_010 = cell_000 - IntVect(0,1,0),
         cell_110 = cell_000 - IntVect(1,1,0),
         cell_001 = cell_000 - IntVect(0,0,1),
         cell_101 = cell_000 - IntVect(1,0,1),
         cell_011 = cell_000 - IntVect(0,1,1);
      
      // Find column in matrix for each face
      // Each face box has different dimensions, and
      // Matrix columns are organised as x-faces first then y- and z-
      // Rows are organised instead as all three components at each node together
      const int
         // Node ID
         nxID_000 = get_cellID(cell_000, len_n),
         nyID_000 = nxID_000 + total_n,
         nzID_000 = nyID_000 + total_n,
         // x-face IDs
         fxID_000 = get_cellID(cell_000, len_fx, nghost),
         fxID_001 = get_cellID(cell_001, len_fx, nghost),
         fxID_010 = get_cellID(cell_010, len_fx, nghost),
         fxID_011 = get_cellID(cell_011, len_fx, nghost),
         // y-face IDs
         fyID_000 = get_cellID(cell_000, len_fy, nghost),
         fyID_001 = get_cellID(cell_001, len_fy, nghost),
         fyID_100 = get_cellID(cell_100, len_fy, nghost),
         fyID_101 = get_cellID(cell_101, len_fy, nghost),
         // z-face IDs
         fzID_000 = get_cellID(cell_000, len_fz, nghost),
         fzID_010 = get_cellID(cell_010, len_fz, nghost),
         fzID_100 = get_cellID(cell_100, len_fz, nghost),
         fzID_110 = get_cellID(cell_110, len_fz, nghost);
      
      // x-component of curl
      curl_y(nxID_000, fyID_101) += grad_z;
      curl_y(nxID_000, fyID_100) -= grad_z;
      curl_z(nxID_000, fzID_100) += grad_y;
      curl_z(nxID_000, fzID_110) -= grad_y;
      curl_y(nxID_000, fyID_001) += grad_z;
      curl_y(nxID_000, fyID_000) -= grad_z;
      curl_z(nxID_000, fzID_000) += grad_y;
      curl_z(nxID_000, fzID_010) -= grad_y;
      // y-component of curl
      curl_z(nyID_000, fzID_110) += grad_x;
      curl_z(nyID_000, fzID_010) -= grad_x;
      curl_x(nyID_000, fxID_010) += grad_z;
      curl_x(nyID_000, fxID_011) -= grad_z;
      curl_z(nyID_000, fzID_100) += grad_x;
      curl_z(nyID_000, fzID_000) -= grad_x;
      curl_x(nyID_000, fxID_000) += grad_z;
      curl_x(nyID_000, fxID_001) -= grad_z;
      // z-component of curl
      curl_x(nzID_000, fxID_011) += grad_y;
      curl_x(nzID_000, fxID_001) -= grad_y;
      curl_y(nzID_000, fyID_001) += grad_x;
      curl_y(nzID_000, fyID_101) -= grad_x;
      curl_x(nzID_000, fxID_010) += grad_y;
      curl_x(nzID_000, fxID_000) -= grad_y;
      curl_y(nzID_000, fyID_000) += grad_x;
      curl_y(nzID_000, fyID_100) -= grad_x;
   });
}

// Compute the curl operator for a given box from nodes to faces
// This function only needs to be computed once per box so speed is not that important
// NB: The box passed should not contain ghost cells
void get_curl_n2f_operator(matrix<Real>& curl_x, matrix<Real>& curl_y, matrix<Real>& curl_z, const Box& bx, const int nghost, const GpuArray<Real,3>& dx) {
   const Real
      grad_x = 1/(2*dx[0]),
      grad_y = 1/(2*dx[1]),
      grad_z = 1/(2*dx[2]);
   
   const Box&
      bx_fx = convert(bx,AMReXConst::btype_fx),
      bx_fy = convert(bx,AMReXConst::btype_fy),
      bx_fz = convert(bx,AMReXConst::btype_fz),
      bx_n = grow(convert(bx,AMReXConst::btype_n), nghost);
   
   const IntVect
      len_fx = bx_fx.length(),
      len_fy = bx_fy.length(),
      len_fz = bx_fz.length(),
      len_n = bx_n.length();
   
   const int total_n = math::product(len_n);

   const IntVect base_index_x { bx_fx.smallEnd() };
   
   ParallelFor(bx_fx, [&](int ii, int jj, int kk) {
      const IntVect
         cell_000 = IntVect(ii, jj, kk) - base_index_x,
         cell_010 = cell_000 + IntVect(0,1,0),
         cell_001 = cell_000 + IntVect(0,0,1),
         cell_011 = cell_000 + IntVect(0,1,1);
      // Find column in matrix for each node
      // Each face box has different dimensions, and
      // Matrix rows are organised as x-faces first then y- and z-
      // Columns are organised instead as all three components at each node together
      const int
         // x-face ID
         fxID_000 = get_cellID(cell_000, len_fx),
         // node IDs
         nyID_000 = get_cellID(cell_000, len_n, nghost) + total_n,
         nyID_001 = get_cellID(cell_001, len_n, nghost) + total_n,
         nyID_010 = get_cellID(cell_010, len_n, nghost) + total_n,
         nyID_011 = get_cellID(cell_011, len_n, nghost) + total_n,
         nzID_000 = nyID_000 + total_n,
         nzID_001 = nyID_001 + total_n,
         nzID_010 = nyID_010 + total_n,
         nzID_011 = nyID_011 + total_n;
         
      curl_x(fxID_000, nyID_000) += grad_z;
      curl_x(fxID_000, nyID_010) += grad_z;
      curl_x(fxID_000, nzID_010) += grad_y;
      curl_x(fxID_000, nzID_011) += grad_y;
      curl_x(fxID_000, nyID_011) -= grad_z;
      curl_x(fxID_000, nyID_001) -= grad_z;
      curl_x(fxID_000, nzID_001) -= grad_y;
      curl_x(fxID_000, nzID_000) -= grad_y;
   });
   
   const IntVect base_index_y { bx_fy.smallEnd() };
   
   ParallelFor(bx_fy, [&](int ii, int jj, int kk) {
      const IntVect
         cell_000 = IntVect(ii, jj, kk) - base_index_y,
         cell_100 = cell_000 + IntVect(1,0,0),
         cell_001 = cell_000 + IntVect(0,0,1),
         cell_101 = cell_000 + IntVect(1,0,1);
      // Find column in matrix for each node
      // Each face box has different dimensions, and
      // Matrix rows are organised as x-faces first then y- and z-
      // Columns are organised instead as all three components at each node together
      const int
         // y-face ID
         fyID_000 = get_cellID(cell_000, len_fy),
         // node IDs
         nxID_000 = get_cellID(cell_000, len_n, nghost),
         nxID_001 = get_cellID(cell_001, len_n, nghost),
         nxID_100 = get_cellID(cell_100, len_n, nghost),
         nxID_101 = get_cellID(cell_101, len_n, nghost),
         nzID_000 = nxID_000 + 2*total_n,
         nzID_001 = nxID_001 + 2*total_n,
         nzID_100 = nxID_100 + 2*total_n,
         nzID_101 = nxID_101 + 2*total_n;
      
      curl_y(fyID_000, nzID_000) += grad_x;
      curl_y(fyID_000, nzID_001) += grad_x;
      curl_y(fyID_000, nxID_001) += grad_z;
      curl_y(fyID_000, nxID_101) += grad_z;
      curl_y(fyID_000, nzID_101) -= grad_x;
      curl_y(fyID_000, nzID_100) -= grad_x;
      curl_y(fyID_000, nxID_100) -= grad_z;
      curl_y(fyID_000, nxID_000) -= grad_z;
   });
   
   const IntVect base_index_z { bx_fz.smallEnd() };
   
   ParallelFor(bx_fz, [&](int ii, int jj, int kk) {
      const IntVect
         cell_000 = IntVect(ii, jj, kk) - base_index_z,
         cell_100 = cell_000 + IntVect(1,0,0),
         cell_010 = cell_000 + IntVect(0,1,0),
         cell_110 = cell_000 + IntVect(1,1,0);
      // Find column in matrix for each node
      // Each face box has different dimensions, and
      // Matrix rows are organised as x-faces first then y- and z-
      // Columns are organised instead as all three components at each node together
      const int
         // z-face ID
         fzID_000 = get_cellID(cell_000, len_fz),
         // node IDs
         nxID_000 = get_cellID(cell_000, len_n, nghost),
         nxID_010 = get_cellID(cell_010, len_n, nghost),
         nxID_100 = get_cellID(cell_100, len_n, nghost),
         nxID_110 = get_cellID(cell_110, len_n, nghost),
         nyID_000 = nxID_000 + total_n,
         nyID_010 = nxID_010 + total_n,
         nyID_100 = nxID_100 + total_n,
         nyID_110 = nxID_110 + total_n;
      
      curl_z(fzID_000, nxID_000) += grad_y;
      curl_z(fzID_000, nxID_100) += grad_y;
      curl_z(fzID_000, nyID_100) += grad_x;
      curl_z(fzID_000, nyID_110) += grad_x;
      curl_z(fzID_000, nxID_110) -= grad_y;
      curl_z(fzID_000, nxID_010) -= grad_y;
      curl_z(fzID_000, nyID_010) -= grad_x;
      curl_z(fzID_000, nyID_000) -= grad_x;
   });
}

// Compute the curl operator for a given box from faces to nodes
// This function only needs to be computed once per box so speed is not that important
// This function returns three separate sparse matrices for the three components of B_f in the input x of Ax
// NB: The box passed should not contain ghost cells
void get_curl_f2n_operator(sp_matrix<Real>& curl_x, sp_matrix<Real>& curl_y, sp_matrix<Real>& curl_z, const Box& bx, const int nghost, const GpuArray<Real,3>& dx) {
   
   const Real
      grad_x = 1/(2*dx[0]),
      grad_y = 1/(2*dx[1]),
      grad_z = 1/(2*dx[2]);
   
   const Box&
      bx_fx = grow(convert(bx,AMReXConst::btype_fx), nghost),
      bx_fy = grow(convert(bx,AMReXConst::btype_fy), nghost),
      bx_fz = grow(convert(bx,AMReXConst::btype_fz), nghost),
      bx_n = convert(bx,AMReXConst::btype_n);
   
   const IntVect
      len_fx = bx_fx.length(),
      len_fy = bx_fy.length(),
      len_fz = bx_fz.length(),
      len_n = bx_n.length();
   
   const int total_n = math::product(len_n);
   
   // *_xy, first dim "x" indicates component of B (thus different matrices), second dim "y" indicates component of E (thus different chunk of matrix)
   // These never match as B_i does not affect E_i
   std::vector<Real>
      dat_xy,
      dat_xz,
      dat_yx,
      dat_yz,
      dat_zx,
      dat_zy;

   std::vector<int>
      row_indices_xy, col_indices_xy,
      row_indices_xz, col_indices_xz,
      row_indices_yx, col_indices_yx,
      row_indices_yz, col_indices_yz,
      row_indices_zx, col_indices_zx,
      row_indices_zy, col_indices_zy;
     
   // 4 Entries per row - i.e. for each dimension pair i,j,
   // 4 values of B_j in neighbouring faces affect the local E_i
   constexpr int cols_per_row = 4;
   
   dat_xy.reserve(cols_per_row*total_n);
   dat_xz.reserve(cols_per_row*total_n);
   dat_yx.reserve(cols_per_row*total_n);
   dat_yz.reserve(cols_per_row*total_n);
   dat_zx.reserve(cols_per_row*total_n);
   dat_zy.reserve(cols_per_row*total_n);
   
   row_indices_xy.reserve(cols_per_row*total_n);
   row_indices_zy.reserve(cols_per_row*total_n);
   row_indices_xz.reserve(cols_per_row*total_n);
   row_indices_yx.reserve(cols_per_row*total_n);
   row_indices_yz.reserve(cols_per_row*total_n);
   row_indices_zx.reserve(cols_per_row*total_n);
   row_indices_zy.reserve(cols_per_row*total_n);
   
   col_indices_xy.reserve(cols_per_row*total_n);
   col_indices_xz.reserve(cols_per_row*total_n);
   col_indices_yx.reserve(cols_per_row*total_n);
   col_indices_yz.reserve(cols_per_row*total_n);
   col_indices_zx.reserve(cols_per_row*total_n);
   col_indices_zy.reserve(cols_per_row*total_n);

   const IntVect base_index { bx_n.smallEnd() };
   
   ParallelFor(bx_n, [&](int ii, int jj, int kk) {
      // Coords of node and adjacent faces
      const IntVect
         cell_000 = IntVect(ii, jj, kk) - base_index,
         cell_100 = cell_000 - IntVect(1,0,0),
         cell_010 = cell_000 - IntVect(0,1,0),
         cell_110 = cell_000 - IntVect(1,1,0),
         cell_001 = cell_000 - IntVect(0,0,1),
         cell_101 = cell_000 - IntVect(1,0,1),
         cell_011 = cell_000 - IntVect(0,1,1);
      
      // Find column in matrix for each face
      // Each face box has different dimensions, and
      // Matrix columns are organised as x-faces first then y- and z-
      // Rows are organised instead as all three components at each node together
      const int
         // Node ID
         nxID_000 = get_cellID(cell_000, len_n),
         nyID_000 = nxID_000 + total_n,
         nzID_000 = nyID_000 + total_n,
         // x-face IDs
         fxID_000 = get_cellID(cell_000, len_fx, nghost),
         fxID_010 = get_cellID(cell_010, len_fx, nghost),
         fxID_001 = get_cellID(cell_001, len_fx, nghost),
         fxID_011 = get_cellID(cell_011, len_fx, nghost),
         // y-face IDs
         fyID_000 = get_cellID(cell_000, len_fy, nghost),
         fyID_100 = get_cellID(cell_100, len_fy, nghost),
         fyID_001 = get_cellID(cell_001, len_fy, nghost),
         fyID_101 = get_cellID(cell_101, len_fy, nghost),
         // z-face IDs
         fzID_000 = get_cellID(cell_000, len_fz, nghost),
         fzID_100 = get_cellID(cell_100, len_fz, nghost),
         fzID_010 = get_cellID(cell_010, len_fz, nghost),
         fzID_110 = get_cellID(cell_110, len_fz, nghost);
      
      // x-component of curl
      dat_yx.push_back(grad_z);
      dat_yx.push_back(grad_z);
      dat_yx.push_back(-grad_z);
      dat_yx.push_back(-grad_z);
      for (int nn=0; nn<4; ++nn) {
         row_indices_yx.push_back(nxID_000);
      }
      col_indices_yx.push_back(fyID_101);
      col_indices_yx.push_back(fyID_001);
      col_indices_yx.push_back(fyID_100);
      col_indices_yx.push_back(fyID_000);

      dat_zx.push_back(-grad_y);
      dat_zx.push_back(-grad_y);
      dat_zx.push_back(grad_y);
      dat_zx.push_back(grad_y);
      for (int nn=0; nn<4; ++nn) {
         row_indices_zx.push_back(nxID_000);
      }
      col_indices_zx.push_back(fzID_110);
      col_indices_zx.push_back(fzID_010);
      col_indices_zx.push_back(fzID_100);
      col_indices_zx.push_back(fzID_000);
      
      // y-component of curl
      dat_zy.push_back(grad_x);
      dat_zy.push_back(-grad_x);
      dat_zy.push_back(grad_x);
      dat_zy.push_back(-grad_x);
      for (int nn=0; nn<4; ++nn) {
         row_indices_zy.push_back(nyID_000);
      }
      col_indices_zy.push_back(fzID_110);
      col_indices_zy.push_back(fzID_010);
      col_indices_zy.push_back(fzID_100);
      col_indices_zy.push_back(fzID_000);

      dat_xy.push_back(-grad_z);
      dat_xy.push_back(-grad_z);
      dat_xy.push_back(grad_z);
      dat_xy.push_back(grad_z);
      for (int nn=0; nn<4; ++nn) {
         row_indices_xy.push_back(nyID_000);
      }
      col_indices_xy.push_back(fxID_011);
      col_indices_xy.push_back(fxID_001);
      col_indices_xy.push_back(fxID_010);
      col_indices_xy.push_back(fxID_000);
      
      // z-component of curl
      dat_xz.push_back(grad_y);
      dat_xz.push_back(-grad_y);
      dat_xz.push_back(grad_y);
      dat_xz.push_back(-grad_y);
      for (int nn=0; nn<4; ++nn) {
         row_indices_xz.push_back(nzID_000);
      }
      col_indices_xz.push_back(fxID_011);
      col_indices_xz.push_back(fxID_001);
      col_indices_xz.push_back(fxID_010);
      col_indices_xz.push_back(fxID_000);

      dat_yz.push_back(-grad_x);
      dat_yz.push_back(grad_x);
      dat_yz.push_back(-grad_x);
      dat_yz.push_back(grad_x);
      for (int nn=0; nn<4; ++nn) {
         row_indices_yz.push_back(nzID_000);
      }
      col_indices_yz.push_back(fyID_101);
      col_indices_yz.push_back(fyID_001);
      col_indices_yz.push_back(fyID_100);
      col_indices_yz.push_back(fyID_000);
   });
   
   curl_x.add_chunk(dat_xy, row_indices_xy, col_indices_xy);
   curl_x.add_chunk(dat_xz, row_indices_xz, col_indices_xz);
   curl_x.finalise();
   
   curl_y.add_chunk(dat_yx, row_indices_yx, col_indices_yx);
   curl_y.add_chunk(dat_yz, row_indices_yz, col_indices_yz);
   curl_y.finalise();
   
   curl_z.add_chunk(dat_zx, row_indices_zx, col_indices_zx);
   curl_z.add_chunk(dat_zy, row_indices_zy, col_indices_zy);
   curl_z.finalise();
}

// Compute the curl operator for a given box from nodes to faces
// This function only needs to be computed once per box so speed is not that important
// NB: The box passed should not contain ghost cells
void get_curl_n2f_operator(sp_matrix<Real>& curl_x, sp_matrix<Real>& curl_y, sp_matrix<Real>& curl_z, const Box& bx, const int nghost, const GpuArray<Real,3>& dx) {

   const Real
      grad_x = 1/(2*dx[0]),
      grad_y = 1/(2*dx[1]),
      grad_z = 1/(2*dx[2]);
   
   const Box&
      bx_fx = convert(bx,AMReXConst::btype_fx),
      bx_fy = convert(bx,AMReXConst::btype_fy),
      bx_fz = convert(bx,AMReXConst::btype_fz),
      bx_n = grow(convert(bx,AMReXConst::btype_n), nghost);
   
   const IntVect
      len_fx = bx_fx.length(),
      len_fy = bx_fy.length(),
      len_fz = bx_fz.length(),
      len_n = bx_n.length();
   
   const int
      total_fx = math::product(len_fx),
      total_fy = math::product(len_fy),
      total_fz = math::product(len_fz),
      total_n = math::product(len_n);

   // 8 Entries per row - i.e. for each dimension pair i,j,
   // 8 values of E_j in neighbouring nodes affect the local B_i
   constexpr int cols_per_row = 8;
   
   std::vector<Real>
      dat_x,
      dat_y,
      dat_z;
   std::vector<int>
      row_indices_x, col_indices_x,
      row_indices_y, col_indices_y,
      row_indices_z, col_indices_z;
   
   dat_x.reserve(cols_per_row*total_fx);
   dat_y.reserve(cols_per_row*total_fy);
   dat_z.reserve(cols_per_row*total_fz);
   
   row_indices_x.reserve(cols_per_row*total_fx);
   row_indices_y.reserve(cols_per_row*total_fy);
   row_indices_z.reserve(cols_per_row*total_fz);
   
   col_indices_x.reserve(cols_per_row*total_fx);
   col_indices_y.reserve(cols_per_row*total_fy);
   col_indices_z.reserve(cols_per_row*total_fz);

   const IntVect base_index_x { bx_fx.smallEnd() };
   
   ParallelFor(bx_fx, [&](int ii, int jj, int kk) {
      const IntVect
         cell_000 = IntVect(ii, jj, kk) - base_index_x,
         cell_010 = cell_000 + IntVect(0,1,0),
         cell_001 = cell_000 + IntVect(0,0,1),
         cell_011 = cell_000 + IntVect(0,1,1);
      
      // Find column in matrix for each node
      // Each face box has different dimensions, and
      // Matrix rows are organised as x-faces first then y- and z-
      // Columns are organised instead as all three components at each node together
      const int
         // x-face ID
         fxID_000 = get_cellID(cell_000, len_fx),
         // node IDs
         nyID_000 = get_cellID(cell_000, len_n, nghost) + total_n,
         nyID_010 = get_cellID(cell_010, len_n, nghost) + total_n,
         nyID_001 = get_cellID(cell_001, len_n, nghost) + total_n,
         nyID_011 = get_cellID(cell_011, len_n, nghost) + total_n,
         nzID_000 = nyID_000 + total_n,
         nzID_010 = nyID_010 + total_n,
         nzID_001 = nyID_001 + total_n,
         nzID_011 = nyID_011 + total_n;

      dat_x.push_back(grad_z);
      dat_x.push_back(grad_z);
      dat_x.push_back(-grad_z);
      dat_x.push_back(-grad_z);
      dat_x.push_back(-grad_y);
      dat_x.push_back(grad_y);
      dat_x.push_back(-grad_y);
      dat_x.push_back(grad_y);
      for (int nn=0; nn<8; ++nn) {
         row_indices_x.push_back(fxID_000);
      }
      col_indices_x.push_back(nyID_000);
      col_indices_x.push_back(nyID_010);
      col_indices_x.push_back(nyID_001);
      col_indices_x.push_back(nyID_011);
      col_indices_x.push_back(nzID_000);
      col_indices_x.push_back(nzID_010);
      col_indices_x.push_back(nzID_001);
      col_indices_x.push_back(nzID_011);
   });

   const IntVect base_index_y { bx_fy.smallEnd() };
   
   ParallelFor(bx_fy, [&](int ii, int jj, int kk) {
      const IntVect
         cell_000 = IntVect(ii, jj, kk) - base_index_y,
         cell_100 = cell_000 + IntVect(1,0,0),
         cell_001 = cell_000 + IntVect(0,0,1),
         cell_101 = cell_000 + IntVect(1,0,1);
      
      // Find column in matrix for each node
      // Each face box has different dimensions, and
      // Matrix rows are organised as x-faces first then y- and z-
      // Columns are organised instead as all three components at each node together
      const int
         // y-face ID
         fyID_000 = get_cellID(cell_000, len_fy),
         // node IDs
         nxID_000 = get_cellID(cell_000, len_n, nghost),
         nxID_100 = get_cellID(cell_100, len_n, nghost),
         nxID_001 = get_cellID(cell_001, len_n, nghost),
         nxID_101 = get_cellID(cell_101, len_n, nghost),
         nzID_000 = nxID_000 + 2*total_n,
         nzID_100 = nxID_100 + 2*total_n,
         nzID_001 = nxID_001 + 2*total_n,
         nzID_101 = nxID_101 + 2*total_n;

      dat_y.push_back(-grad_z);
      dat_y.push_back(-grad_z);
      dat_y.push_back(grad_z);
      dat_y.push_back(grad_z);
      dat_y.push_back(grad_x);
      dat_y.push_back(-grad_x);
      dat_y.push_back(grad_x);
      dat_y.push_back(-grad_x);
      for (int nn=0; nn<8; ++nn) {
         row_indices_y.push_back(fyID_000);
      }
      col_indices_y.push_back(nxID_000);
      col_indices_y.push_back(nxID_100);
      col_indices_y.push_back(nxID_001);
      col_indices_y.push_back(nxID_101);
      col_indices_y.push_back(nzID_000);
      col_indices_y.push_back(nzID_100);
      col_indices_y.push_back(nzID_001);
      col_indices_y.push_back(nzID_101);
   });

   const IntVect base_index_z { bx_fz.smallEnd() };
   
   ParallelFor(bx_fz, [&](int ii, int jj, int kk) {
      const IntVect
         cell_000 = IntVect(ii, jj, kk) - base_index_z,
         cell_100 = cell_000 + IntVect(1,0,0),
         cell_010 = cell_000 + IntVect(0,1,0),
         cell_110 = cell_000 + IntVect(1,1,0);
      
      // Find column in matrix for each node
      // Each face box has different dimensions, and
      // Matrix rows are organised as x-faces first then y- and z-
      // Columns are organised instead as all three components at each node together
      const int
         // z-face ID
         fzID_000 = get_cellID(cell_000, len_fz),
         // node IDs
         nxID_000 = get_cellID(cell_000, len_n, nghost),
         nxID_100 = get_cellID(cell_100, len_n, nghost),
         nxID_010 = get_cellID(cell_010, len_n, nghost),
         nxID_110 = get_cellID(cell_110, len_n, nghost),
         nyID_000 = nxID_000 + total_n,
         nyID_100 = nxID_100 + total_n,
         nyID_010 = nxID_010 + total_n,
         nyID_110 = nxID_110 + total_n;

      dat_z.push_back(grad_y);
      dat_z.push_back(grad_y);
      dat_z.push_back(-grad_y);
      dat_z.push_back(-grad_y);
      dat_z.push_back(-grad_x);
      dat_z.push_back(grad_x);
      dat_z.push_back(-grad_x);
      dat_z.push_back(grad_x);
      for (int nn=0; nn<8; ++nn) {
         row_indices_z.push_back(fzID_000);
      }
      col_indices_z.push_back(nxID_000);
      col_indices_z.push_back(nxID_100);
      col_indices_z.push_back(nxID_010);
      col_indices_z.push_back(nxID_110);
      col_indices_z.push_back(nyID_000);
      col_indices_z.push_back(nyID_100);
      col_indices_z.push_back(nyID_010);
      col_indices_z.push_back(nyID_110);
   });

   curl_x.add_chunk(dat_x, row_indices_x, col_indices_x);
   curl_y.add_chunk(dat_y, row_indices_y, col_indices_y);
   curl_z.add_chunk(dat_z, row_indices_z, col_indices_z);
}
