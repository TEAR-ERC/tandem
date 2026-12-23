#ifndef TANDEM_GF_CHECKPOINT_MATRIX_H
#define TANDEM_GF_CHECKPOINT_MATRIX_H

#include <petscis.h>
#include <petscmat.h>
#include <petscviewer.h>

#include <algorithm>
#include <climits>
#include <cstddef>
#include <limits>
#include <utility>
#include <vector>

namespace tndm::detail {

// PETSc's dense binary MatLoad/MatView can pass all local entries to one
// MPI-IO call. That count is limited to a 32-bit MPI integer. Keep the PETSc
// binary matrix format, but transfer bounded runs of row-major file data.
// The limit is in scalar entries, not bytes.
constexpr PetscInt gf_checkpoint_chunk_entries = 8 * 1024 * 1024;

inline PetscErrorCode gf_checkpoint_rows_per_chunk(PetscInt columns, PetscInt limit,
                                                   PetscInt* rows) {
    PetscFunctionBeginUser;
    PetscCheck(columns > 0 && columns <= limit && limit <= INT_MAX, PETSC_COMM_SELF,
               PETSC_ERR_ARG_OUTOFRANGE,
               "GF checkpoint column count must fit within the chunk limit");
    *rows = std::max<PetscInt>(1, limit / columns);
    PetscFunctionReturn(PETSC_SUCCESS);
}

// Write the native PETSc dense binary representation without allocating a
// second local matrix or issuing an MPI operation with m_local * N entries.
inline PetscErrorCode write_gf_checkpoint_matrix(Mat matrix, PetscViewer viewer,
                                                 PetscInt limit = gf_checkpoint_chunk_entries) {
    PetscFunctionBeginUser;
    MPI_Comm comm = PetscObjectComm((PetscObject)matrix);
    PetscInt M, N, first, last, lda, chunkRows;
    PetscCall(MatGetSize(matrix, &M, &N));
    PetscCall(MatGetOwnershipRange(matrix, &first, &last));
    PetscCall(MatDenseGetLDA(matrix, &lda));
    PetscCall(gf_checkpoint_rows_per_chunk(N, limit, &chunkRows));

    PetscInt header[4] = {MAT_FILE_CLASSID, M, N, MATRIX_BINARY_FORMAT_DENSE};
    PetscCall(PetscViewerBinaryWrite(viewer, header, 4, PETSC_INT));
    MPI_File file;
    MPI_Offset dataOffset;
    PetscCall(PetscViewerBinaryGetMPIIODescriptor(viewer, &file));
    PetscCall(PetscViewerBinaryGetMPIIOOffset(viewer, &dataOffset));

    const PetscScalar* values;
    PetscCall(MatDenseGetArrayRead(matrix, &values));
    std::vector<PetscScalar> buffer(static_cast<std::size_t>(std::min(chunkRows, last - first)) *
                                    N);
    for (PetscInt row = first; row < last;) {
        PetscInt countRows = std::min(chunkRows, last - row);
        PetscMPIInt count = static_cast<PetscMPIInt>(countRows * N);
        for (PetscInt i = 0; i < countRows; ++i) {
            for (PetscInt j = 0; j < N; ++j) {
                buffer[static_cast<std::size_t>(i) * N + j] =
                    values[(row - first + i) + static_cast<std::size_t>(lda) * j];
            }
        }
        MPI_Offset offset = dataOffset + static_cast<MPI_Offset>(row) * N * sizeof(PetscScalar);
        PetscCall(
            MPIU_File_write_at(file, offset, buffer.data(), count, MPIU_SCALAR, MPI_STATUS_IGNORE));
        row += countRows;
    }
    PetscCall(MatDenseRestoreArrayRead(matrix, &values));
    // The viewer is closed immediately after this call.
    PetscCallMPI(MPI_Barrier(comm));
    PetscFunctionReturn(PETSC_SUCCESS);
}

// Read into the current row layout. When present, permutation maps each new
// fault element to its old checkpoint index. Both the traction rows and slip
// columns are permuted here, avoiding large PETSc dense matrix products.
// Older checkpoints written by MatView may use the dense-as-sparse format.
inline PetscErrorCode read_gf_checkpoint_matrix(PetscViewer viewer, Mat matrix, IS permutation,
                                                PetscInt rowBlock, PetscInt colBlock,
                                                PetscInt limit = gf_checkpoint_chunk_entries) {
    PetscFunctionBeginUser;
    MPI_Comm comm = PetscObjectComm((PetscObject)matrix);
    PetscInt M, N, first, last, lda, chunkRows, header[4];
    PetscCall(MatGetSize(matrix, &M, &N));
    PetscCall(MatGetOwnershipRange(matrix, &first, &last));
    PetscCall(MatDenseGetLDA(matrix, &lda));
    PetscCall(gf_checkpoint_rows_per_chunk(N, limit, &chunkRows));
    PetscCall(PetscViewerBinaryRead(viewer, header, 4, nullptr, PETSC_INT));
    PetscCheck(header[0] == MAT_FILE_CLASSID && header[1] == M && header[2] == N, comm,
               PETSC_ERR_FILE_UNEXPECTED, "GF checkpoint matrix dimensions do not match");
    PetscCheck(rowBlock > 0 && colBlock > 0 && M % rowBlock == 0 && N % colBlock == 0 &&
                   M / rowBlock == N / colBlock,
               comm, PETSC_ERR_ARG_SIZ, "Invalid GF checkpoint block sizes");

    bool sparseFormat = header[3] != MATRIX_BINARY_FORMAT_DENSE;
    if (sparseFormat) {
        // PETSc MatView's default binary representation stores row lengths,
        // column indices and then values. A dense matrix has N entries per row.
        std::vector<PetscInt> lengths(M);
        PetscCall(PetscViewerBinaryRead(viewer, lengths.data(), M, nullptr, PETSC_INT));
        PetscCheck(std::all_of(lengths.begin(), lengths.end(), [N](PetscInt n) { return n == N; }),
                   comm, PETSC_ERR_FILE_UNEXPECTED, "GF checkpoint is not a dense matrix");
    }

    MPI_File file;
    MPI_Offset indexOffset, dataOffset;
    PetscCall(PetscViewerBinaryGetMPIIODescriptor(viewer, &file));
    PetscCall(PetscViewerBinaryGetMPIIOOffset(viewer, &indexOffset));
    dataOffset = indexOffset;
    if (sparseFormat) {
        dataOffset += static_cast<MPI_Offset>(M) * N * sizeof(PetscInt);
    }
    MPI_Offset fileSize;
    PetscCallMPI(MPI_File_get_size(file, &fileSize));
    PetscCheck(fileSize >= dataOffset + static_cast<MPI_Offset>(M) * N * sizeof(PetscScalar), comm,
               PETSC_ERR_FILE_UNEXPECTED, "Truncated GF checkpoint matrix");

    PetscInt facets = M / rowBlock;
    std::vector<PetscInt> newToOld;
    if (permutation) {
        IS gathered = nullptr;
        PetscInt n;
        const PetscInt* indices;
        PetscCall(ISAllGather(permutation, &gathered));
        PetscCall(ISGetSize(gathered, &n));
        PetscCheck(n == facets, comm, PETSC_ERR_ARG_SIZ, "Invalid GF permutation size");
        PetscCall(ISGetIndices(gathered, &indices));
        newToOld.assign(indices, indices + n);
        PetscCall(ISRestoreIndices(gathered, &indices));
        PetscCall(ISDestroy(&gathered));
        std::vector<bool> seen(facets, false);
        for (auto old : newToOld) {
            PetscCheck(old >= 0 && old < facets && !seen[old], comm, PETSC_ERR_ARG_WRONG,
                       "Invalid GF facet permutation");
            seen[old] = true;
        }
    }

    // Sort locally owned rows by file position so consecutive rows can be read
    // together, even when the new partition differs from the checkpoint.
    std::vector<std::pair<PetscInt, PetscInt>> rows;
    rows.reserve(last - first);
    for (PetscInt row = first; row < last; ++row) {
        PetscInt old = permutation ? newToOld[row / rowBlock] * rowBlock + row % rowBlock : row;
        rows.emplace_back(old, row - first);
    }
    std::sort(rows.begin(), rows.end());
    std::vector<PetscInt> oldColumns(N);
    for (PetscInt col = 0; col < N; ++col) {
        oldColumns[col] = permutation ? newToOld[col / colBlock] * colBlock + col % colBlock : col;
    }
    std::size_t capacity =
        static_cast<std::size_t>(std::min<PetscInt>(chunkRows, last - first)) * N;
    std::vector<PetscScalar> buffer(capacity);
    std::vector<PetscInt> indices(sparseFormat ? capacity : 0);
    PetscScalar* values;
    PetscCall(MatDenseGetArray(matrix, &values));
    bool validIndices = true;
    for (std::size_t begin = 0; begin < rows.size();) {
        std::size_t end = begin + 1;
        while (end < rows.size() && end - begin < static_cast<std::size_t>(chunkRows) &&
               rows[end].first == rows[end - 1].first + 1) {
            ++end;
        }
        PetscMPIInt count = static_cast<PetscMPIInt>((end - begin) * N);
        MPI_Offset entry = static_cast<MPI_Offset>(rows[begin].first) * N;
        PetscCall(MPIU_File_read_at(file, dataOffset + entry * sizeof(PetscScalar), buffer.data(),
                                    count, MPIU_SCALAR, MPI_STATUS_IGNORE));
        if (sparseFormat) {
            PetscCall(MPIU_File_read_at(file, indexOffset + entry * sizeof(PetscInt),
                                        indices.data(), count, MPIU_INT, MPI_STATUS_IGNORE));
            for (PetscMPIInt k = 0; k < count; ++k) {
                if (indices[k] != k % N)
                    validIndices = false;
            }
        }
        for (PetscInt col = 0; col < N; ++col) {
            for (std::size_t i = begin; i < end; ++i) {
                values[static_cast<std::size_t>(lda) * col + rows[i].second] =
                    buffer[(i - begin) * N + oldColumns[col]];
            }
        }
        begin = end;
    }
    PetscCall(MatDenseRestoreArray(matrix, &values));
    int valid = validIndices ? 1 : 0, allValid;
    PetscCallMPI(MPI_Allreduce(&valid, &allValid, 1, MPI_INT, MPI_MIN, comm));
    PetscCheck(allValid, comm, PETSC_ERR_FILE_UNEXPECTED,
               "GF checkpoint has noncanonical dense column indices");
    PetscCall(MatAssemblyBegin(matrix, MAT_FINAL_ASSEMBLY));
    PetscCall(MatAssemblyEnd(matrix, MAT_FINAL_ASSEMBLY));
    PetscFunctionReturn(PETSC_SUCCESS);
}

} // namespace tndm::detail

#endif
