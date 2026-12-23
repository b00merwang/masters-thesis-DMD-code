close all;clear;  clc;

figure;set(gcf,'position',[100 100 800 700])
format long; k=256;
x=linspace(0,2*pi,k+1);x=x(1:end-1);y=x;
[Y X]=meshgrid(y,x);
% for i=1000:1:1010
%     if i<10
%     st=strcat('../Cases/diff/bin000',num2str(i));
%     elseif i<100
%     st=strcat('../Cases/diff/bin00',num2str(i));
%     elseif i<1000
%     st=strcat('../Cases/diff/bin0',num2str(i));
%     else
%     st=strcat('../Cases/diff/bin',num2str(i));
% %     end

% for i=1000:1:1200
%     i
%     st=strcat('bin0',num2str(i));
% fid=fopen(st,'rb');
% data=fread(fid,[1 1],'*float');
% data=fread(fid,[1 inf],'*double');
% fclose(fid);
% data=reshape(data,k,k,3);
% u=data(:,:,1);v=data(:,:,2);
% c=data(:,:,3);
% % [uy ux]=gradient(u,y,x);[vy vx]=gradient(v,y,x);
% % om=uy-vx;
% % ind=find(c>1);c(ind)=1;
% % ind=find(c<0);c(ind)=0;
%  pcolor(x,x,v');shading interp;colorbar
% % daspect([1,1,1])
% % set(gca,'fontsize',18)
% % title('\omega')
%  drawnow
% % ww(i-999)=sum(u(:).^2+v(:).^2);
% end
% plot(ww)

ss='Sch1/Eddy'%/Da8/Hyp';
% 
for i=1000:1 :1200
    i
%     if i<10
%     st=strcat('../Cases/',ss,'/bin0000',num2str(i));
%     elseif i<100
%     st=strcat('../Cases/',ss,'/bin000',num2str(i));
%     elseif i<1000
%     st=strcat('../Cases/',ss,'/bin00',num2str(i));
%     elseif i<10000
%     st=strcat('../Cases/',ss,'/bin0',num2str(i));
%     else
%     st=strcat('../Cases/',ss,'/bin',num2str(i));
%     end
% fid=fopen(st,'rb');
% data=fread(fid,[1 1],'*float');
% data=fread(fid,[1 inf],'*double');
% fclose(fid);
% data=reshape(data,k,k,3);
% om=data(:,:,3);
% ooo(i+1)=sum(om(:).^2);
% 
% subplot(2,2,1)
% pcolor(data(:,:,3)');shading interp;
% daspect([1,1,1]);axis tight
% set(gca,'fontsize',18)
% title('\omega')
% colorbar
%     if i<10
%     st=strcat('../Cases/',ss,'/Th0000',num2str(i));
%     elseif i<100
%     st=strcat('../Cases/',ss,'/Th000',num2str(i));
%     elseif i<1000
%     st=strcat('../Cases/',ss,'/Th00',num2str(i));
%     elseif i<10000
%     st=strcat('../Cases/',ss,'/Th0',num2str(i));
%     else
%     st=strcat('../Cases/',ss,'/Th',num2str(i));
%     end
    if i<10
    st=strcat('Th0000',num2str(i));
    elseif i<100
    st=strcat('Th000',num2str(i));
    elseif i<1000
    st=strcat('Th00',num2str(i));
    elseif i<10000
    st=strcat('Th0',num2str(i));
    else
    st=strcat('Th',num2str(i));
    end

fid=fopen(st,'rb');
data=fread(fid,[1 1],'*float');
data=fread(fid,[1 inf],'*double');
fclose(fid);
data=reshape(data,k,k,3);
%subplot(2,2,2)
pcolor(x,x,data(:,:,1));shading interp;colorbar
drawnow

% set(gca,'fontsize',18)
% daspect([1,1,1])
% % caxis([.6 1.9])
% title('C')

% % subplot(2,2,2)
% % pcolor(x,x,data(:,:,2)');shading interp;colorbar
% % daspect([1,1,1])
% % set(gca,'fontsize',18)
% % % caxis([.3 2.1])
% % title('B')
% % subplot(2,2,4)
% % pcolor(x,x,data(:,:,3)');shading interp;colorbar
% % daspect([1,1,1])
% % set(gca,'fontsize',18)
% % caxis([.0 .5])
% % title('Z')
% drawnow
% 
% % N=data(:,:,1);B=data(:,:,2);
% % BC(i-999)=sum(N(:).*B(:))/length(N(:));
% % NB(i-999)=sum(N(:).*1)/length(N(:));
% 
% % N(i+1-1000)=data(316,198,1);
% % P(i+1-1000)=data(316,198,2);
% % Z(i+1-1000)=data(316,198,3);
end
% % t=0:.2:200*.2;
% % % subplot(2,2,1)
% % % plot(t,BC,t,NB)
% % Adv=sum(BC-NB)*.2