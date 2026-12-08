module ch4Mod
  ! Stand-in for CLM's ch4Mod in the harness: the type alone, with the one field
  ! BareGroundFluxes writes (CLM's module brings much of the biogeochemistry, which CTSM's
  ! test build does not compile).
  use shr_kind_mod, only : r8 => shr_kind_r8
  implicit none
  private
  type, public :: ch4_type
     real(r8), pointer :: grnd_ch4_cond_patch(:)  ! tracer conductance for boundary layer [m/s]
  end type ch4_type
end module ch4Mod
