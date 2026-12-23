      SUBROUTINE CODE143_DRAW(PHASE)
      IMPLICIT NONE
      REAL*8 PHASE
      LOGICAL OPENED
      SAVE OPENED
      DATA OPENED /.FALSE./
      IF (.NOT.OPENED) THEN
        OPEN(UNIT=143,FILE='code143_forcing.dat',STATUS='OLD',
     &       ACTION='READ')
        OPEN(UNIT=144,FILE='code143_forcing_used.dat',STATUS='NEW',
     &       ACTION='WRITE')
        OPENED=.TRUE.
      END IF
      READ(143,*,END=900) PHASE
      WRITE(144,'(ES26.17E3)') PHASE
      RETURN
  900 STOP 'Code 143 forcing tape ended before the solver'
      END
