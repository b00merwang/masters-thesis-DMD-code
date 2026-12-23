% Finish Code 54 using its completed checkpoints. No downloads or refitting.
% Paste this complete block in the MATLAB Command Window.
script54=which('kolmogorov_flow_54_flow_loss_training');
assert(~isempty(script54) && isfile(script54), ...
    'Code 54 must be saved as kolmogorov_flow_54_flow_loss_training.m.');
text54=fileread(script54);
assert(contains(text54,'flow_loss_comparison.mat') ...
    && contains(text54,'checkpoints'),'Unexpected Code 54 source.');

% Work on a separate script. Keep the original code and workspace intact.
text54=regexprep(text54,'(?m)^[ \t]*clear[ \t]*;[ \t]*','');
text54=regexprep(text54,'\<load\s*\(','loadCopy54(');
text54=regexprep(text54,'\<(lbfgsState|lbfgsupdate)\s*\(', ...
    'stopTraining54(');
assert(contains(text54,'stopTraining54('),'Training guard was not installed.');
text54=strrep(text54, ...
    'Ten fits: two losses x five paired seeds. No hyperparameter grid.', ...
    'Recovering ten completed runs. Training is blocked.');
text54=strrep(text54, ...
    'Finished runs are reused. Unfinished runs restart from their original initialization.', ...
    'Reusing saved runs. Recovery stops if a completed run is unavailable.');

helpers54=[
    "function S=loadCopy54(file,varargin)"
    "localFile=[tempname '.mat'];"
    "[ok,message]=copyfile(file,localFile);"
    "assert(ok,message);"
    "cleanup=onCleanup(@()delete(localFile));"
    "S=load(localFile,varargin{:});"
    "key=regexp(char(file),'loss_([0-9]+)_seed_([0-9]+)[.]mat','tokens','once');"
    "if ~isempty(key)"
    "assert(isfield(S,'run') && isstruct(S.run),'Missing saved run.');"
    "R=S.run;"
    "assert(R.training_id==str2double(key{1}) && R.seed==str2double(key{2}),'Run identity does not match its filename.');"
    "assert(isequal(R.finished,true),'A saved run is unfinished. Training is blocked.');"
    "assert(iscell(R.checkpoints) && numel(R.checkpoints)==numel(R.cfg.budgets) && all(~cellfun(@isempty,R.checkpoints)),'Incomplete checkpoints.');"
    "end"
    "end"
    ""
    "function varargout=stopTraining54(varargin)"
    "error('Code54:RecoveryOnly','A completed checkpoint is unavailable. Training is blocked.');"
    "end"
];
finish54=fullfile(fileparts(script54),'kolmogorov_flow_54_finish_saved.m');
fid54=fopen(finish54,'wt');
assert(fid54>=0,'Cannot write the recovery script: %s',finish54);
fprintf(fid54,'%s\n%s\n',text54,char(strjoin(helpers54,newline)));
[message54,error54]=ferror(fid54);
closed54=fclose(fid54);
assert(error54==0 && closed54==0, ...
    'Cannot finish writing the recovery script: %s',message54);
fprintf('Running summary recovery: %s\n',finish54);
addpath(fileparts(finish54));
kolmogorov_flow_54_finish_saved
