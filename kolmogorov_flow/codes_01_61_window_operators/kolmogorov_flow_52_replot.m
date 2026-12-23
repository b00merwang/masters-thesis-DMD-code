% Code 52 replot: saved tables only. No fitting or forecasts are rerun.
clear; clc;
base=pwd;
if isfolder(thesis_drive_root()), base=thesis_drive_root(); end
source=fullfile(base,'kolmogorov_high_rank_results','pidmd_shift', ...
    'rank_sweep_36','selected_windows_37','coupling_42', ...
    'window_audit_46','soft_shift_52','soft_shift_comparison.mat');
assert(isfile(source),'Saved results not found. Set source to your Code 52 MAT file.');
S=load(source,'cfg','forecast_table','selected_table','origin_table','benchmark_table');
plotSaved52(fileparts(source),S.cfg,S.forecast_table,S.selected_table, ...
    S.origin_table,S.benchmark_table);
fprintf('Code 52 replot finished. Saved numerical results were not changed.\n');


function report=plotSaved52(folder,cfg,F,S,O,B)
% Write vector PDFs using file I/O only. No MATLAB graphics objects.
if isfolder(thesis_drive_root())
    folder=fullfile(thesis_drive_root(),'Code52_Overleaf_Figures');
else
    folder=fullfile(folder,'Code52_Overleaf_Figures');
end
if ~isfolder(folder), mkdir(folder); end
n=height(F); labels=cell(n,1);
for k=1:n
    labels{k}=sprintf('%.3g',F.beta(k));
end
labels{find(F.beta==0,1)}='0 (ordinary)';
labels{find(isinf(F.beta),1)}='Inf (exact)';
names=cell(3,1);
for k=1:3
    names{k}=sprintf('kolmogorov_flow_52_soft_shift__figure_%02d.pdf',k);
end
Y=[F.standard_Q(:)';repmat(B.strong_existing_baseline_Q,1,n); ...
    repmat(B.field_error_goal,1,n)];
pdfChart52(fullfile(folder,names{1}),1:n,Y,labels, ...
    {'Fitted operator','Stronger baseline','10% improvement goal'}, ...
    sprintf('Rank %d, window %d: field error',cfg.r,cfg.w), ...
    'Shift penalty beta','20-step standard full-field error',[true false false]);
Y=[F.reference_spectrum_RMSE(:)'; ...
    repmat(B.exact_reference_spectrum_RMSE,1,n); ...
    repmat(B.spectrum_error_goal,1,n)];
pdfChart52(fullfile(folder,names{2}),1:n,Y,labels, ...
    {'Fitted operator','Exact piDMD baseline','10% improvement goal'}, ...
    'Spectral error against fixed piDMD references', ...
    'Shift penalty beta','20-step spectral RMSE',[true false false]);
selected=sortrows(O(O.beta==S.beta,:),'origin_snapshot');
exact=sortrows(O(isinf(O.beta),:),'origin_snapshot');
assert(isequal(selected.origin_snapshot,exact.origin_snapshot));
x=selected.origin_snapshot(:)';
labels=arrayfun(@(v)sprintf('%d',v),x,'UniformOutput',false);
Y=[selected.standard_Q(:)';exact.standard_Q(:)';selected.persistence_Q(:)'];
pdfChart52(fullfile(folder,names{3}),x,Y,labels, ...
    {sprintf('Selected beta = %.3g',S.beta),'Exact piDMD','Field persistence'}, ...
    'Field error at each validation origin','Origin snapshot', ...
    '20-step standard full-field error',[true true true]);
report=table((1:3)',repmat({'pdf'},3,1),names,true(3,1), ...
    repmat({''},3,1),'VariableNames', ...
    {'figure_index','format','filename','success','message'});
writetable(report,fullfile(folder,'plot_export_log.csv'));
zip_file=fullfile(folder,'overleaf_plots_52.zip');
zip(zip_file,names,folder);
disp(report(:,{'figure_index','format','success'}))
fprintf('Saved three vector PDFs and ZIP: %s\n',zip_file);
end

function pdfChart52(path,x,Y,ticklabels,legends,title_text,xlabel_text,ylabel_text,markers)
% Small vector-chart writer. All coordinates are in PDF points.
W=780; H=460; L=86; bottom=86; width=650; height=278;
x=x(:)';
assert(size(Y,2)==numel(x) && numel(ticklabels)==numel(x));
valid=Y(isfinite(Y));
assert(~isempty(valid) && all(valid>=0),'Expected finite nonnegative error data.');
maximum=max(valid); if maximum==0, maximum=1; end
raw=maximum/5; magnitude=10^floor(log10(raw));
steps=[1 2 2.5 5 10]*magnitude;
step=steps(find(steps>=raw,1));
top=ceil(1.05*maximum/step)*step;
padding=max((max(x)-min(x))*0.06,0.25);
xmin=min(x)-padding; xmax=max(x)+padding;
px=L+(x-xmin)/(xmax-xmin)*width;
colors=[0.08 0.32 0.66;0.85 0.32 0.10;0.13 0.52 0.28];
styles={'[] 0 d','[6 3] 0 d','[2 3] 0 d'};
c=sprintf('1 1 1 rg 0 0 %g %g re f\n',W,H);
c=[c,pdfText52(W/2,423,title_text,15,'center',false)];
for value=0:step:top
    py=bottom+value/top*height;
    c=[c,sprintf('0.88 0.88 0.88 RG 0.5 w [] 0 d %.3f %.3f m %.3f %.3f l S\n', ...
        L,py,L+width,py),pdfText52(L-10,py-3,sprintf('%.3g',value),10,'right',false)]; %#ok<AGROW>
end
c=[c,sprintf('0 0 0 RG 0.8 w [] 0 d %g %g %g %g re S\n',L,bottom,width,height)];
for k=1:numel(x)
    c=[c,sprintf('%.3f %g m %.3f %g l S\n',px(k),bottom,px(k),bottom-4), ...
        pdfText52(px(k),bottom-20,ticklabels{k},10,'center',false)]; %#ok<AGROW>
end
for series=1:size(Y,1)
    color=colors(mod(series-1,size(colors,1))+1,:);
    c=[c,sprintf('%.3f %.3f %.3f RG %.3f %.3f %.3f rg 1.6 w %s\n', ...
        color(1),color(2),color(3),color(1),color(2),color(3), ...
        styles{mod(series-1,numel(styles))+1})]; %#ok<AGROW>
    active=false;
    for k=1:numel(x)
        if ~isfinite(Y(series,k))
            if active, c=[c,sprintf('S\n')]; end %#ok<AGROW>
            active=false; continue
        end
        py=bottom+Y(series,k)/top*height;
        operation='l'; if ~active, operation='m'; end
        c=[c,sprintf('%.3f %.3f %s\n',px(k),py,operation)]; %#ok<AGROW>
        active=true;
    end
    if active, c=[c,sprintf('S\n')]; end %#ok<AGROW>
    if markers(series)
        for k=1:numel(x)
            if isfinite(Y(series,k))
                py=bottom+Y(series,k)/top*height;
                c=[c,sprintf('%.3f %.3f %.3f rg %.3f %.3f 4 4 re f\n', ...
                    color(1),color(2),color(3),px(k)-2,py-2)]; %#ok<AGROW>
                if series==1
                    c=[c,pdfText52(px(k),py+9,sprintf('%.5g',Y(series,k)), ...
                        9,'center',false)]; %#ok<AGROW>
                end
            end
        end
    end
end
c=[c,pdfText52(L+width/2,42,xlabel_text,11,'center',false), ...
    pdfText52(24,bottom+height/2,ylabel_text,11,'center',true)];
for series=1:numel(legends)
    lx=L+(series-1)*width/numel(legends);
    color=colors(mod(series-1,size(colors,1))+1,:);
    c=[c,sprintf('%.3f %.3f %.3f RG 1.6 w %s %.3f 18 m %.3f 18 l S\n', ...
        color(1),color(2),color(3), ...
        styles{mod(series-1,numel(styles))+1},lx,lx+23), ...
        pdfText52(lx+29,15,legends{series},9,'left',false)]; %#ok<AGROW>
end
writePdf52(path,c,W,H);
fprintf('Saved %s\n',path);
end

function command=pdfText52(x,y,value,size,align,rotate)
value=char(string(value));
value=strrep(strrep(value,char(10),' '),char(13),' ');
% Helvetica width estimate is used only to position labels.
offset=0;
if strcmp(align,'center'), offset=-0.25*size*numel(value); end
if strcmp(align,'right'), offset=-0.50*size*numel(value); end
value=strrep(value,'\','\\');
value=strrep(value,'(','\('); value=strrep(value,')','\)');
if rotate
    matrix=sprintf('0 1 -1 0 %.3f %.3f',x,y+offset);
else
    matrix=sprintf('1 0 0 1 %.3f %.3f',x+offset,y);
end
command=sprintf('0 0 0 rg BT /F1 %g Tf %s Tm (%s) Tj ET\n',size,matrix,value);
end

function writePdf52(path,content,W,H)
% One-page PDF with a standard Helvetica font and an exact byte-offset xref.
objects={ ...
    '<< /Type /Catalog /Pages 2 0 R >>'; ...
    '<< /Type /Pages /Kids [3 0 R] /Count 1 >>'; ...
    sprintf(['<< /Type /Page /Parent 2 0 R /MediaBox [0 0 %g %g] ' ...
        '/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>'],W,H); ...
    '<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>'; ...
    sprintf('<< /Length %d >>\nstream\n%sendstream',numel(uint8(content)),content)};
temporary=[path '.partial'];
fid=fopen(temporary,'wb'); assert(fid>=0,'Could not open PDF output file.');
cleanup=onCleanup(@()fclose(fid));
fwrite(fid,uint8(sprintf('%%PDF-1.4\n')),'uint8');
offsets=zeros(numel(objects),1);
for k=1:numel(objects)
    offsets(k)=ftell(fid);
    fwrite(fid,uint8(sprintf('%d 0 obj\n%s\nendobj\n',k,objects{k})),'uint8');
end
start=ftell(fid);
fwrite(fid,uint8(sprintf('xref\n0 %d\n0000000000 65535 f \n',numel(objects)+1)),'uint8');
for k=1:numel(offsets)
    fwrite(fid,uint8(sprintf('%010d 00000 n \n',offsets(k))),'uint8');
end
fwrite(fid,uint8(sprintf(['trailer\n<< /Size %d /Root 1 0 R >>\n' ...
    'startxref\n%d\n%%%%EOF\n'],numel(objects)+1,start)),'uint8');
[message,error_number]=ferror(fid); assert(error_number==0,message);
clear cleanup
[ok,message]=movefile(temporary,path,'f'); assert(ok,message);
end
