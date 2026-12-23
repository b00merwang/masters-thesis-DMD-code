% Paste this complete block into the SAME MATLAB Command Window.
% It preserves the last in-memory run and checks files. It never trains.
% Do not clear the workspace before running it.
root54=fullfile(thesis_drive_root(),'kolmogorov_high_rank_results', ...
    'pidmd_shift','rank_sweep_36','selected_windows_37', ...
    'coupling_42','flow_loss_54');

if exist('run','var')==1 && isstruct(run) && isscalar(run) ...
        && isfield(run,'checkpoints') && isfield(run,'training_id')
    memory_run54=run;
    backup54=fullfile(thesis_drive_root(), ...
        ['Code54_last_run_backup_' datestr(now,'yyyymmdd_HHMMSS_FFF') '.mat']);
    try
        save(backup54,'memory_run54','-v7');
        verify54=load(backup54,'-mat','memory_run54');
        assert(isequaln(verify54.memory_run54,memory_run54));
        fprintf('Preserved the last in-memory run: %s\n',backup54);
    catch error54
        fprintf('Disk backup failed: %s\n',error54.message);
        fprintf('The extra copy memory_run54 remains in your workspace.\n');
    end
end

listing54=dir(fullfile(root54,'loss*'));
if ~isempty(listing54)
    listing_table54=struct2table(listing54);
    disp(listing_table54(:,{'name','bytes','isdir'}))
end

rows54=cell(10,8);
k54=0;
for arm54=1:2
    for seed54=1:5
        k54=k54+1;
        file54=fullfile(root54,sprintf('loss_%d_seed_%d.mat',arm54,seed54));
        info54=dir(file54);
        bytes54=NaN;
        if ~isempty(info54), bytes54=info54(1).bytes; end
        readable54=false; finished54=false; route54=""; message54="";
        for local54=[false true]
            temporary54='';
            try
                if local54
                    temporary54=[tempname '.mat'];
                    [ok54,text54]=copyfile(file54,temporary54);
                    assert(ok54,text54);
                    loaded54=load(temporary54,'-mat','run');
                    route54="local copy";
                else
                    loaded54=load(file54,'-mat','run');
                    route54="direct";
                end
                assert(isfield(loaded54,'run') && isstruct(loaded54.run) ...
                    && isfield(loaded54.run,'finished'),'Missing run record.');
                readable54=true;
                finished54=isequal(loaded54.run.finished,true);
                message54="";
                if ~isempty(temporary54) && isfile(temporary54), delete(temporary54); end
                break
            catch error54
                message54=string(error54.identifier);
                if strlength(message54)==0, message54=string(error54.message); end
                if ~isempty(temporary54) && isfile(temporary54), delete(temporary54); end
                if ~isfile(file54), break; end
            end
        end
        rows54(k54,:)={arm54,seed54,bytes54,isfolder(file54), ...
            readable54,finished54,route54,message54};
    end
end
recovery_table54=cell2table(rows54,'VariableNames', ...
    {'arm','seed','bytes','is_directory','readable','finished','read_route','error_id'});
disp(recovery_table54)
fprintf('Readable completed runs: %d of 10. No training was started.\n', ...
    sum(recovery_table54.readable & recovery_table54.finished));
