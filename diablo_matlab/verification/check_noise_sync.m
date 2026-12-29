function check_noise_sync(M)
addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab')); dc=diablo_config('case1'); op=diablo_operators(dc);
L=load(fullfile(M,'long_71','long_71_bases.mat'),'bases','cfg'); B=L.bases{L.cfg.ranks==200};
pairs=[8 9; 10 11];
for p=1:2
  a=pairs(p,1); b=pairs(p,2); sa=stp(M,a); sb=stp(M,b); idx=1:100:min(numel(sa),numel(sb))-200; n=numel(idx);
  Xa=zeros(200,n); Xb=Xa; Xbs=Xa;
  for j=1:n, Xa(:,j)=prj(rq(M,a,sa(idx(j)),op),B); Xb(:,j)=prj(rq(M,b,sb(idx(j)),op),B); Xbs(:,j)=prj(rq(M,b,sb(idx(j)+137),op),B); end
  m=mean([Xa Xb],2); A=Xa-m; Bq=Xb-m; Bs=Xbs-m; r=sqrt(mean(sum([A Bq].^2,1)));
  dE=mean(sqrt(sum((A-Bq).^2,1)))/r; dS=mean(sqrt(sum((A-Bs).^2,1)))/r; cE=mean(sum(A.*Bq,1)./sqrt(sum(A.^2,1).*sum(Bq.^2,1))); cS=mean(sum(A.*Bs,1)./sqrt(sum(A.^2,1).*sum(Bs.^2,1)));
  fprintf('runs %d vs %d (%d pairs): distance at equal relative time %.3f, shifted 137 saves %.3f (independent ~1.41); correlation %.3f vs %.3f\n',a,b,n,dE,dS,cE,cS);
end
end
function s=stp(M,i), d=dir(fullfile(M,sprintf('long_run_%d',i),'diablo.saved.*')); s=sort(cellfun(@(x) str2double(x(end-6:end)),{d.name})); s=s(251:end); end
function Q=rq(M,i,t,op), s=diablo_restart('read',fullfile(M,sprintf('long_run_%d',i),sprintf('diablo.saved.%07d',t))); Q=[reshape(diablo_transform('inverse',s.u_hat,op),[],1); reshape(diablo_transform('inverse',s.w_hat,op),[],1)]; end
function C=prj(Q,bas)
F=fft(reshape(Q,256,256,2,[]),[],2)/sqrt(256); C=zeros(bas.r,size(Q,2));
for t=1:numel(bas.blocks), b=bas.blocks{t}; fb=reshape(F(:,b.f,:,:),512,[]); if b.real_mode, C(b.rows,:)=b.U'*real(fb); else, c=b.U'*fb; C(b.rows,:)=sqrt(2)*[real(c);imag(c)]; end, end
end
