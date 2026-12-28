! Run recorded Warp CPU kernels on an OpenMP team. Optional, but needed beyond about ten cores:
!     gfortran -O2 -fopenmp -shared -fPIC src/gpumpm/team.f90 -o src/gpumpm/libteam.so
! Every thread owns a fixed list of tasks per stage and waits for the others after each stage.
! team.py pins the threads, so a thread always works on the same particles, which then stay in the
! memory next to its core. Numbers below 1e-38 (FP32) are flushed to zero: they carry no
! information here, but slow a CPU down by a large factor.
!
! Returns the number of steps done. That is less than `steps` if a kernel left a non-zero in `flags`,
! and -1, with no step done, if OpenMP gave a team of another size: tasks would be left out.
integer(c_int) function gpumpm_run(steps, stages, threads, first, kernels, bounds, args, nflags, flags) &
    bind(C, name="gpumpm_run") result(done)
  use iso_c_binding
  use ieee_arithmetic, only: ieee_get_underflow_mode, ieee_set_underflow_mode
  use omp_lib, only: omp_get_num_threads, omp_get_thread_num
  implicit none
  integer(c_int), value :: steps, stages, threads, nflags
  integer(c_int), intent(in) :: first(0:threads, stages)     ! thread t runs tasks first(t)+1 ... first(t+1)
  type(c_funptr), intent(in) :: kernels(*)
  type(c_ptr), intent(in) :: bounds(*), args(*)
  integer(c_int), volatile :: flags(nflags)      ! written by kernels

  abstract interface
    subroutine kernel(bounds, args) bind(C)
      import :: c_ptr
      type(c_ptr), value :: bounds, args
    end subroutine
  end interface
  procedure(kernel), pointer :: run
  integer :: me, step, stage, task
  logical :: gradual

  done = -1
  !$omp parallel num_threads(threads) private(me, step, stage, task, run, gradual)
  me = omp_get_thread_num()
  if (omp_get_num_threads() == threads) then
    call ieee_get_underflow_mode(gradual)
    call ieee_set_underflow_mode(gradual=.false.)
    do step = 1, steps
      do stage = 1, stages
        do task = first(me, stage) + 1, first(me + 1, stage)
          call c_f_procpointer(kernels(task), run)
          call run(bounds(task), args(task))
        end do
        !$omp barrier
      end do
      if (me == 0) done = step
      if (any(flags /= 0)) exit       ! all threads see the same: nobody writes flags before the next barrier
    end do
    call ieee_set_underflow_mode(gradual)
  end if
  !$omp end parallel
end function
