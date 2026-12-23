function out = diablo_restart(action,path,varargin)
%DIABLO_RESTART Read/write the original two-record sequential Fortran files.
% Supports 4/8-byte record markers, 4/8-byte header integers, both byte orders.
% SPDX-License-Identifier: GPL-2.0-or-later
switch char(action)
    case {'read','read_scalar'}
        scalar_only = strcmp(char(action),'read_scalar');
        [fid,fmt,header] = openFortran(path);
        cleanup = onCleanup(@() fclose(fid)); %#ok<NASGU>
        nx = header(1); ny = header(2); nz = header(3);
        assert(ny == 1 && header(4) == 3,'Requires a 2-D periodic restart.');
        shape = [floor(nx/3)+1,2*floor(nz/3)+1];
        n = prod(shape);
        nfields = 3; if scalar_only, nfields = 1; end
        record_bytes = fread(fid,1,fmt.marker_type);
        assert(isequal(record_bytes,16*n*nfields),'Unexpected Fourier data record.');
        data = fread(fid,2*n*nfields,'double=>double');
        trailer = fread(fid,1,fmt.marker_type);
        assert(numel(data) == 2*n*nfields && isequal(trailer,record_bytes), ...
            'Truncated or invalid Fortran restart: %s.',path);
        assert(isempty(fread(fid,1,'uint8')),'Unexpected additional restart records.');
        data = complex(data(1:2:end),data(2:2:end));
        assert(all(isfinite(data)),'Restart contains nonfinite coefficients.');
        out.nx = nx; out.ny = ny; out.nz = nz;
        out.time = header(5); out.step = header(6);
        out.record_format = fmt;
        if scalar_only
            out.theta = reshape(data,shape);
        else
            data = reshape(data,[shape,3]);
            out.u_hat = data(:,:,1); out.omega = data(:,:,2);
            out.w_hat = data(:,:,3);
        end
    case {'write','write_scalar'}
        state = varargin{1}; cfg = varargin{2};
        if isfield(state,'record_format')
            fmt = state.record_format;
        else
            fmt.machine = 'ieee-le'; fmt.marker_type = 'uint32';
            fmt.integer_type = 'int64'; fmt.header_bytes = 48;
        end
        assert(~isfile(path),'Refusing to overwrite %s.',path);
        fid = fopen(path,'wb',fmt.machine);
        assert(fid >= 0,'Cannot create %s.',path);
        cleanup = onCleanup(@() fclose(fid)); %#ok<NASGU>
        fwrite(fid,fmt.header_bytes,fmt.marker_type);
        fwrite(fid,[cfg.nx,1,cfg.nz,3],fmt.integer_type);
        fwrite(fid,state.time,'double'); fwrite(fid,state.step,fmt.integer_type);
        fwrite(fid,fmt.header_bytes,fmt.marker_type);
        if strcmp(char(action),'write_scalar')
            values = state.theta(:);
        else
            values = [state.u_hat(:);state.omega(:);state.w_hat(:)];
        end
        bytes = 16*numel(values);
        fwrite(fid,bytes,fmt.marker_type);
        data = zeros(2,numel(values));
        data(1,:) = real(values).'; data(2,:) = imag(values).';
        count = fwrite(fid,data,'double');
        assert(count == numel(data),'Incomplete restart write.');
        fwrite(fid,bytes,fmt.marker_type);
        out = path;
    otherwise
        error('Unknown restart action: %s.',char(action));
end
end

function [fid,fmt,header] = openFortran(path)
machines = {'ieee-le','ieee-be'};
markers = {'uint32','uint64'};
fid = -1;
for m = 1:numel(machines)
    for r = 1:numel(markers)
        trial = fopen(path,'rb',machines{m});
        assert(trial >= 0,'Cannot read %s.',path);
        n = fread(trial,1,markers{r});
        if isequal(n,48), int_type = 'int64';
        elseif isequal(n,28), int_type = 'int32';
        else, fclose(trial); continue;
        end
        dims = fread(trial,4,int_type);
        time = fread(trial,1,'double');
        step = fread(trial,1,int_type);
        tail = fread(trial,1,markers{r});
        if numel(dims) == 4 && numel(time) == 1 && numel(step) == 1 ...
                && isequal(tail,n) && all(dims(1:3) > 0) ...
                && all(dims(1:3) < 100000) && dims(4) == 3
            fid = trial;
            fmt.machine = machines{m}; fmt.marker_type = markers{r};
            fmt.integer_type = int_type; fmt.header_bytes = n;
            header = [dims(:)',time,step];
            return;
        end
        fclose(trial);
    end
end
error('Unrecognized sequential Fortran restart: %s.',path);
end
