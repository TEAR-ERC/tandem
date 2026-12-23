#include "../app/form/GfCheckpointMatrix.h"

#include <petscviewer.h>

#include <cmath>
#include <cstdio>
#include <cstring>

using namespace tndm::detail;

static PetscErrorCode make_matrix(Mat* matrix) {
    PetscFunctionBeginUser;
    constexpr PetscInt facets = 7, rowBlock = 3, colBlock = 2;
    PetscCall(MatCreateDense(PETSC_COMM_WORLD, PETSC_DECIDE, PETSC_DECIDE, facets * rowBlock,
                             facets * colBlock, nullptr, matrix));
    PetscInt first, last, lda;
    PetscScalar* a;
    PetscCall(MatGetOwnershipRange(*matrix, &first, &last));
    PetscCall(MatDenseGetLDA(*matrix, &lda));
    PetscCall(MatDenseGetArray(*matrix, &a));
    for (PetscInt j = 0; j < facets * colBlock; ++j) {
        for (PetscInt i = first; i < last; ++i) {
            a[i - first + static_cast<std::size_t>(lda) * j] = 1000 * i + j + 0.125;
        }
    }
    PetscCall(MatDenseRestoreArray(*matrix, &a));
    PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode write_files() {
    PetscFunctionBeginUser;
    Mat matrix;
    PetscViewer viewer;
    PetscCall(make_matrix(&matrix));
    for (int format = 0; format < 3; ++format) {
        const char* names[] = {"gf-chunked.bin", "gf-native.bin", "gf-legacy.bin"};
        PetscCall(PetscViewerBinaryOpen(PETSC_COMM_WORLD, names[format], FILE_MODE_WRITE, &viewer));
        PetscCall(PetscViewerBinarySetUseMPIIO(viewer, PETSC_TRUE));
        if (format == 0) {
            PetscCall(write_gf_checkpoint_matrix(matrix, viewer, 17));
        } else {
            if (format == 1)
                PetscCall(PetscViewerPushFormat(viewer, PETSC_VIEWER_NATIVE));
            PetscCall(MatView(matrix, viewer));
            if (format == 1)
                PetscCall(PetscViewerPopFormat(viewer));
        }
        PetscCall(PetscViewerDestroy(&viewer));
    }
    PetscCall(MatDestroy(&matrix));
    PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode read_files() {
    PetscFunctionBeginUser;
    constexpr PetscInt facets = 7, rowBlock = 3, colBlock = 2;
    int rank, size;
    PetscCallMPI(MPI_Comm_rank(PETSC_COMM_WORLD, &rank));
    PetscCallMPI(MPI_Comm_size(PETSC_COMM_WORLD, &size));
    PetscInt firstFacet = facets * rank / size, lastFacet = facets * (rank + 1) / size;
    std::vector<PetscInt> perm(lastFacet - firstFacet);
    for (PetscInt i = firstFacet; i < lastFacet; ++i)
        perm[i - firstFacet] = (3 * i + 2) % facets;
    IS permutation;
    PetscCall(ISCreateGeneral(PETSC_COMM_WORLD, lastFacet - firstFacet, perm.data(),
                              PETSC_COPY_VALUES, &permutation));
    const char* names[] = {"gf-chunked.bin", "gf-native.bin", "gf-legacy.bin"};
    for (auto name : names) {
        for (bool reorder : {false, true}) {
            Mat matrix;
            PetscViewer viewer;
            PetscCall(MatCreateDense(PETSC_COMM_WORLD, PETSC_DECIDE, PETSC_DECIDE,
                                     facets * rowBlock, facets * colBlock, nullptr, &matrix));
            PetscCall(PetscViewerBinaryOpen(PETSC_COMM_WORLD, name, FILE_MODE_READ, &viewer));
            PetscCall(PetscViewerBinarySetUseMPIIO(viewer, PETSC_TRUE));
            PetscCall(read_gf_checkpoint_matrix(viewer, matrix, reorder ? permutation : nullptr,
                                                rowBlock, colBlock, 17));
            PetscCall(PetscViewerDestroy(&viewer));
            PetscInt first, last, lda;
            const PetscScalar* a;
            PetscCall(MatGetOwnershipRange(matrix, &first, &last));
            PetscCall(MatDenseGetLDA(matrix, &lda));
            PetscCall(MatDenseGetArrayRead(matrix, &a));
            for (PetscInt j = 0; j < facets * colBlock; ++j) {
                for (PetscInt i = first; i < last; ++i) {
                    PetscInt oldI =
                        reorder ? ((3 * (i / rowBlock) + 2) % facets) * rowBlock + i % rowBlock : i;
                    PetscInt oldJ =
                        reorder ? ((3 * (j / colBlock) + 2) % facets) * colBlock + j % colBlock : j;
                    PetscCheck(a[i - first + static_cast<std::size_t>(lda) * j] ==
                                   1000 * oldI + oldJ + 0.125,
                               PETSC_COMM_SELF, PETSC_ERR_PLIB, "GF checkpoint value mismatch");
                }
            }
            PetscCall(MatDenseRestoreArrayRead(matrix, &a));
            // The loaded matrix must be ready for the solver's MatMult.
            Vec x, y;
            PetscCall(MatCreateVecs(matrix, &x, &y));
            PetscCall(VecSet(x, 1.0));
            PetscCall(MatMult(matrix, x, y));
            const PetscScalar* result;
            PetscCall(VecGetArrayRead(y, &result));
            for (PetscInt i = first; i < last; ++i) {
                PetscInt oldI =
                    reorder ? ((3 * (i / rowBlock) + 2) % facets) * rowBlock + i % rowBlock : i;
                PetscInt n = facets * colBlock;
                PetscCheck(result[i - first] == 1000 * oldI * n + n * (n - 1) / 2 + 0.125 * n,
                           PETSC_COMM_SELF, PETSC_ERR_PLIB, "GF checkpoint MatMult mismatch");
            }
            PetscCall(VecRestoreArrayRead(y, &result));
            PetscCall(VecDestroy(&x));
            PetscCall(VecDestroy(&y));
            PetscCall(MatDestroy(&matrix));
        }
    }
    // The chunked writer must also remain readable by PETSc itself.
    Mat expected, loaded;
    PetscViewer viewer;
    PetscCall(make_matrix(&expected));
    PetscCall(MatCreate(PETSC_COMM_WORLD, &loaded));
    PetscCall(MatSetType(loaded, MATDENSE));
    PetscCall(PetscViewerBinaryOpen(PETSC_COMM_WORLD, names[0], FILE_MODE_READ, &viewer));
    PetscCall(PetscViewerBinarySetUseMPIIO(viewer, PETSC_TRUE));
    PetscCall(MatLoad(loaded, viewer));
    PetscBool equal;
    PetscCall(MatEqual(expected, loaded, &equal));
    PetscCheck(equal, PETSC_COMM_WORLD, PETSC_ERR_PLIB, "PETSc could not read chunked checkpoint");
    PetscCall(PetscViewerDestroy(&viewer));
    PetscCall(MatDestroy(&loaded));
    PetscCall(MatDestroy(&expected));
    PetscCall(ISDestroy(&permutation));
    PetscFunctionReturn(PETSC_SUCCESS);
}

int main(int argc, char** argv) {
    PetscInitialize(&argc, &argv, nullptr, nullptr);
    bool write = argc > 1 && std::strcmp(argv[1], "read") == 0 ? false : true;
    bool read = argc > 1 && std::strcmp(argv[1], "write") == 0 ? false : true;
    PetscErrorCode error = write ? write_files() : PETSC_SUCCESS;
    if (!error && read)
        error = read_files();
    PetscFinalize();
    return static_cast<int>(error);
}
