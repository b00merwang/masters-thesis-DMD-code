function cfg = diablo_config(case_name)
%DIABLO_CONFIG Read the supplied Fortran input files for the active 2-D case.
% SPDX-License-Identifier: GPL-2.0-or-later
% Derived from Diablo by Thomas Bewley, John Taylor, and Wenbo Tang.
if nargin == 0, case_name = 'case1'; end
root = fileparts(mfilename('fullpath'));
folder = fullfile(root,'cases',char(case_name));
assert(isfolder(folder),'Unknown bundled case: %s.',char(case_name));
cfg.case_name = char(case_name);
cfg.case_folder = folder;
g = fileread(fullfile(folder,'grid_def'));
cfg.nx = gridValue(g,'NX');
cfg.ny = gridValue(g,'NY');
cfg.nz = gridValue(g,'NZ');
cfg.n_scalars = gridValue(g,'N_TH');
d = dataLines(fullfile(folder,'input.dat'));
p = dataLines(fullfile(folder,'input_per.dat'));
names = regexp(d{1},'''([^'']+)''','tokens');
cfg.flavor = strtrim(names{1}{1});
cfg.scalar_flavor = strtrim(names{2}{1});
cfg.scalar_initialization = strtrim(names{3}{1});
cfg.use_mpi_in_source = logicalValue(d{2},1);
cfg.les = logicalValue(d{2},2);
v = numbers(d{3});
cfg.nu = v(1); cfg.lx = v(2); cfg.ly = v(3); cfg.lz = v(4);
v = numbers(d{4}); cfg.num_periodic = v(1);
assert(~logicalValue(d{4},1),'This port starts from the supplied restart.');
v = numbers(d{5});
cfg.n_steps = v(1); cfg.dt = v(2);
flags = logicalTokens(d{5});
cfg.reset_time = flags(1); cfg.variable_dt = flags(2);
v = numbers(d{6});
cfg.save_every = v(2); cfg.stats_every = v(3);
cfg.create_scalar = logicalValue(d{7},1);
cfg.filter_scalar = logicalValue(d{8},1);
v = numbers(d{8}); cfg.filter_every = v(1);
v = numbers(d{9});
cfg.richardson = v(1); cfg.prandtl = v(2); cfg.reaction = v(3);
v = numbers(p{2}); cfg.time_method = v(1);
cfg.truck = logicalValue(p{5},1); cfg.gusts = logicalValue(p{5},2);
cfg.background_gradient = logicalValue(p{6},1);
cfg.restart_file = fullfile(folder,'diablo.start');
cfg.scalar_restart_file = '';
cfg.output_folder = '';                 % New timestamped folder when empty.
cfg.write_fortran = true;              % Original packed restart format.
cfg.write_bin = true;                  % Additional physical [u,omega,w] files.
cfg.first_bin = 0;
cfg.plot_every = 20;                   % 0 disables live plots.
cfg.show_plots = true;
cfg.progress_every = 20;
cfg.forcing_target = 2.5;              % periodic.f: EK0=2.5d0.
cfg.forcing_index = [2 2];             % Zero-based retained Fourier indices.
cfg.source_integer_damping = true;    % Preserve implicit INTEGER kkk.
cfg.source_default_reals = true;      % Preserve single-real literals.
cfg.source_stale_streamfunction = true;
cfg.output_velocity = 'source_last_stage';
end

function n = gridValue(s,key)
t = regexp(s,['(?i)PARAMETER\s*\(\s*' key '\s*=\s*(\d+)'],'tokens','once');
assert(~isempty(t),'Missing grid parameter %s.',key);
n = str2double(t{1});
end

function rows = dataLines(path)
lines = regexp(fileread(path),'\r\n|\n|\r','split');
rows = {};
for j = 1:numel(lines)
    s = strtrim(lines{j});
    if isempty(s) || any(s(1) == ['C','c','!','#']), continue; end
    rows{end+1} = s; %#ok<AGROW>
end
end

function v = numbers(s)
s = regexprep(s,'''[^'']*''',' ');
s = regexprep(s,'(?i)\.(TRUE|FALSE)\.',' ');
s = regexprep(s,'[dD]([+-]?\d+)','e$1');
t = regexp(s,'[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?','match');
v = str2double(t);
end

function v = logicalTokens(s)
t = regexp(s,'(?i)\.(TRUE|FALSE)\.','tokens');
v = false(1,numel(t));
for j = 1:numel(t), v(j) = strcmpi(t{j}{1},'TRUE'); end
end

function v = logicalValue(s,j)
t = logicalTokens(s);
assert(numel(t) >= j,'Missing Fortran logical value.');
v = t(j);
end
