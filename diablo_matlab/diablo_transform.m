function out = diablo_transform(direction,in,op)
%DIABLO_TRANSFORM The source's normalized, packed, two-thirds Fourier layout.
% Rows: kx=0:NX/3. Columns: kz=[0:NZ/3,-NZ/3:-1].
% SPDX-License-Identifier: GPL-2.0-or-later
switch char(direction)
    case 'forward'
        assert(isequal(size(in),[op.nx op.nz]) && isreal(in));
        a = fft(in,[],1)/op.nx;
        a = fft(a(1:op.nkx+1,:),[],2)/op.nz;
        out = a(:,op.z_indices);
    case 'inverse'
        assert(isequal(size(in),op.shape));
        a = complex(zeros(op.nkx+1,op.nz));
        a(:,op.z_indices) = in;
        a = ifft(a,[],2)*op.nz;
        b = complex(zeros(op.nx,op.nz));
        % FFTW real transforms ignore the imaginary zero-x coefficient.
        b(1,:) = real(a(1,:));
        b(2:op.nkx+1,:) = a(2:end,:);
        b(op.nx-(1:op.nkx)+1,:) = conj(a(2:end,:));
        out = real(ifft(b,[],1))*op.nx;
    otherwise
        error('Unknown transform direction: %s.',char(direction));
end
end
