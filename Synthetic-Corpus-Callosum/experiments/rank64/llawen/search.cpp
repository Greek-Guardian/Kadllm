#include <vector>
#include <cstdint>
#include <iostream>
#include <fstream>
#include <unordered_map>
#include <algorithm>
using namespace std;
using s=vector<int>;
uint64_t h(int *x){uint64_t v=0;for(int i=0;i<5;i++)v=v*314159+x[i];return v;}
int main(int argc,char **argv){
 unordered_multimap<uint64_t,pair<int,int>> tab;
 vector<s> q;int n;
 while(cin>>n){s a(n);for(auto& x:a)cin>>x;for(int i=0;i+5<=n;i++)tab.emplace(h(&a[i]),make_pair((int)q.size(),i));q.push_back(a);}
 for(int i=1;i<argc;i++){
 ifstream f(argv[i],ios::binary|ios::ate);long z=f.tellg();if(z<=0||z%4)return 1;
 f.seekg(0);s a(z/4);if(!f.read((char*)a.data(),z))return 2;
 s best(q.size());
 for(int j=0;j+5<=a.size();j++){
 auto range=tab.equal_range(h(&a[j]));
 for(auto t=range.first;t!=range.second;t++){auto [k,l]=t->second;
 if(l&&j&&q[k][l-1]==a[j-1])continue;
 int n=0;while(l+n<q[k].size()&&j+n<a.size()&&q[k][l+n]==a[j+n])n++;best[k]=max(best[k],n);
 }}
 for(auto n:best)cout<<n<<" ";cout<<endl;
 }}
