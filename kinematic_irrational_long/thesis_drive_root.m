function root = thesis_drive_root()
%THESIS_DRIVE_ROOT Folder that holds the thesis MATLAB Drive files.
% MATLAB Online keeps them in '/MATLAB Drive', which stays the default.
% On desktop MATLAB, point the scripts at the synced copy before running:
%   setenv('THESIS_DRIVE_ROOT','/Users/<you>/MATLAB-Drive')
% Only the folder searched for inputs and outputs changes; no numerical
% setting, selection rule or saved result depends on it.
root = getenv('THESIS_DRIVE_ROOT');
if isempty(root)
    root = '/MATLAB Drive';
end
end
