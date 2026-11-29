// Periodic additive hard-sphere Monte Carlo. Supply actual diameters, box, seed and sweeps.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>
using Vec=std::array<double,3>;
struct Fluid {
    double L, mean, width;
    int nside, N;
    std::mt19937_64 rng;
    std::uniform_real_distribution<double> U{0.,1.};
    std::vector<double> d;
    std::vector<Vec> p, travel;
    std::vector<std::vector<int>> cells, near;
    std::vector<int> membership;
    Fluid(std::vector<double> sizes,double side,uint64_t seed):L(side),rng(seed),d(sizes){
        N=d.size();mean=0;for(double v:d)mean+=v/N;
        nside=std::floor(L/(1.0002 * (*std::max_element(d.begin(), d.end()))));
        if(nside<3)throw std::runtime_error("Too few cells");
        width=L/nside;int count=nside*nside*nside;
        cells.resize(count); near.resize(count); membership.resize(N); p.resize(N);travel.resize(N);
        for(int i=0;i<count;i++){
            int z=i%nside,y=(i/nside)%nside,x=i/(nside*nside);
            for(int a=-1;a<=1;a++)for(int b=-1;b<=1;b++)for(int c=-1;c<=1;c++)
                near[i].push_back(index((x+a+nside)%nside,(y+b+nside)%nside,(z+c+nside)%nside));
        }
        for(auto& r:p)for(double& v:r)v=U(rng)*L;
        std::shuffle(d.begin(),d.end(),rng); rebuild();
    }
    int index(int a,int b,int c){return (a*nside+b)*nside+c;}
    int cell(const Vec& r){return index(std::min(nside-1,(int)(r[0]/width)),std::min(nside-1,(int)(r[1]/width)),std::min(nside-1,(int)(r[2]/width)));}
    double wrap(double x){return x<0?x+L:(x>=L?x-L:x);}
    double delta(double x){return x>0.5*L?x-L:(x< -0.5*L?x+L:x);}
    void rebuild(){
        for(auto& c:cells)c.clear();
        for(int i=0;i<N;i++){membership[i]=cell(p[i]);cells[membership[i]].push_back(i);}
    }
    bool allowed(int i,const Vec& trial,double di,int skip=-1){
        for(int c:near[cell(trial)])for(int j:cells[c]){
            if(j==i || j==skip)continue;
            double t=.5*(di+d[j]);double x=delta(trial[0]-p[j][0]);
            if(std::abs(x)>=t)continue;
            double y=delta(trial[1]-p[j][1]);double z=delta(trial[2]-p[j][2]);
            if(x*x+y*y+z*z<t*t)return false;
        }
        return true;
    }
    int initialize(){
        // A soft overlap descent constructs a disordered, valid starting point only.
        for(int it=0;it<12000;it++){
            std::vector<Vec> force(N,Vec{0,0,0});double worst=0;
            for(int i=0;i<N;i++)for(int c:near[membership[i]])for(int j:cells[c]){
                if(j<=i)continue;
                double m=.5*(d[i]+d[j])*1.00012;
                Vec v;double r2=0;for(int k=0;k<3;k++){v[k]=delta(p[i][k]-p[j][k]);r2+=v[k]*v[k];}
                if(r2>=m*m)continue;
                double r=std::sqrt(r2),over=m-r;worst=std::max(worst,over);
                for(int k=0;k<3;k++){double a=over*v[k]/r;force[i][k]+=a;force[j][k]-=a;}
            }
            if(worst<.0007){
                for(int i=0;i<N;i++)if(!allowed(i,p[i],d[i]))throw std::runtime_error("Overlap at initialization");
                return it;
            }
            for(int i=0;i<N;i++)for(int k=0;k<3;k++)p[i][k]=wrap(p[i][k]+.42*force[i][k]);
            rebuild();
        }
        throw std::runtime_error("Overlap descent did not converge");
    }
    void sample(int sweeps){
        std::uniform_int_distribution<int> pick(0,N-1);
        double step=.10*mean,accepted=0,attempted=0,aswap=0,nswap=0;int batch=0;
        for(int sw=0;sw<sweeps;sw++){
            for(int m=0;m<N;m++){
                int i=pick(rng); Vec trial,s;
                for(int k=0;k<3;k++){s[k]=(2*U(rng)-1)*step;trial[k]=wrap(p[i][k]+s[k]);}
                attempted++;
                if(allowed(i,trial,d[i])){
                    int c=cell(trial);
                    if(c!=membership[i]){
                        auto& old=cells[membership[i]];auto q=std::find(old.begin(),old.end(),i);
                        *q=old.back();old.pop_back();cells[c].push_back(i);membership[i]=c;
                    }
                    accepted++;batch++;p[i]=trial;
                    for(int k=0;k<3;k++)travel[i][k]+=s[k];
                }
                if(m%5==0){
                    int j=pick(rng);if(d[j]==d[i])continue;
                    nswap++;
                    // The mutual contact diameter stays constant on swapping diameters.
                    int larger=(d[i]<d[j])?i:j,other=(larger==i)?j:i;
                    if(allowed(larger,p[larger],d[other],other)){std::swap(d[i],d[j]);aswap++;}
                }
            }
            if((sw+1)%40==0){
                if(sw<240){double rate=batch/(40.*N);step*=std::exp(std::clamp(rate-.36,-.18,.18));}
                batch=0;
            }
        }
        for(int i=0;i<N;i++)if(!allowed(i,p[i],d[i]))throw std::runtime_error("Overlap at output");
        double msd=0;for(auto r:travel)for(double x:r)msd+=x*x/(N*mean*mean);
        std::cerr<<" acceptance="<<accepted/attempted<<" swap="<<aswap/nswap<<" msd_d2="<<msd<<" step_nm="<<step;
    }
};
int main(int argc,char** argv){
    if(argc!=6){std::cerr<<"sizes.txt L seed sweeps output.csv\n";return 1;}
    std::ifstream in(argv[1]); std::vector<double> d; double a;while(in>>a)d.push_back(a);
    if(d.empty())return 2;
    Fluid f(d,std::stod(argv[2]),std::stoull(argv[3]));
    std::cerr<<"N="<<d.size()<<" relax_steps="<<f.initialize();
    f.sample(std::stoi(argv[4]));std::cerr<<"\n";
    std::ofstream out(argv[5]);out<<"x_nm,y_nm,z_nm,diameter_nm\n"<<std::setprecision(12);
    for(int i=0;i<f.N;i++)out<<f.p[i][0]<<","<<f.p[i][1]<<","<<f.p[i][2]<<","<<f.d[i]<<"\n";
}
