install spack

```bash
    cd ~
    git clone --depth=2 https://github.com/spack/spack.git
    . spack/share/spack/setup-env.sh
```

add to spack packages (``spack config edit packages``):

```yaml
    packages:
      all:
        variants: [cuda_arch=100]
      gcc:
        externals:
        - spec: gcc@15.3.0 languages:='c,c++,fortran'
          prefix: /opt/apps/gcc/15.3.0
          modules:
          - gcc/15.3.0
          extra_attributes:
            compilers:
              c: /opt/apps/gcc/15.3.0/bin/gcc
              cxx: /opt/apps/gcc/15.3.0/bin/g++
              fortran: /opt/apps/gcc/15.3.0/bin/gfortran
      opencl:
        buildable: false
      openmpi:
        buildable: false
        externals:
        - spec: openmpi@5.0.11+cuda cuda_arch=100 ~java~memchecker~rocm~static~wrapper-rpath fabrics=ucx schedulers=none
          prefix: /opt/apps/gcc15/cuda13/openmpi/5.0.11
          modules:
          - gcc/15.3.0
          - cuda/13.3
          - ucx/1.22.0
          - ucc/1.9.0
          - openmpi/5.0.11
      c:
       require: gcc@15.3.0
      cxx:
       require: gcc@15.3.0
      fortran:
       require: gcc@15.3.0
      cuda:
        externals:
        - spec: cuda@13.3.73
          prefix: /home1/apps/nvidia/Linux_aarch64/26.9/cuda/13.3
        buildable: false
```


find some additional modules:

```bash
    spack external find
```


Then install

```
spack install tandem@1.3 polynomial_degree=3 domain_dimension=3 +cuda
```

