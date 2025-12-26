#include <mutex>
#include <string>
#include <fstream>
#include <iostream>

#include <assert.h>
#include <ros/ros.h>
#include <Eigen/Dense>
#include <Eigen/StdVector>
#include <sensor_msgs/Imu.h>
#include <sensor_msgs/PointCloud2.h>
#include <geometry_msgs/PoseArray.h>
#include <tf/transform_broadcaster.h>

#include <pcl/io/pcd_io.h>
#include <pcl/point_types.h>
#include <pcl/common/time.h>
#include <pcl/common/common.h>
#include <pcl/console/parse.h>
#include <pcl/search/kdtree.h>
#include <pcl/common/geometry.h>
#include <pcl/common/centroid.h>
#include <pcl/ModelCoefficients.h>
#include <pcl/common/transforms.h>
#include <pcl/kdtree/kdtree_flann.h>
#include <pcl_conversions/pcl_conversions.h>
#include <pcl/sample_consensus/model_types.h>
#include <pcl/sample_consensus/method_types.h>
#include <pcl/segmentation/sac_segmentation.h>

#include "hba.hpp"
#include "tools.hpp"
#include "mypcl.hpp"

using namespace std;
using namespace Eigen;

string file_path;
int THR_NUM;

double computeEntropy(pcl::PointCloud<PointType>::Ptr cloud)
{
    // 声明一个4D的向量来存储点云的质心坐标（由于pcl中的点云通常是3D，因此质心包含4个分量）
    Eigen::Vector4f centroid;

    // 创建一个3x3的单位矩阵用于存储协方差矩阵。协方差矩阵在这里是标准化的（归一化）
    Eigen::Matrix3f covarianceMatrixNormalized = Eigen::Matrix3f::Identity();

    // 计算点云的质心，将计算结果存储到`centroid`中
    pcl::compute3DCentroid(*cloud, centroid);

    // 计算点云的标准化协方差矩阵，结果存储在`covarianceMatrixNormalized`中
    // `centroid`是作为计算协方差矩阵的参考点
    pcl::computeCovarianceMatrixNormalized(*cloud, centroid, covarianceMatrixNormalized);

    // 计算协方差矩阵与常数(2 * M_PI * M_E)的乘积的行列式
    // 这里`M_PI`是圆周率，`M_E`是自然对数的底数（e）
    double determinant = static_cast<double>(((2 * M_PI * M_E) * covarianceMatrixNormalized).determinant());

    // 返回熵，熵是通过对协方差矩阵乘积行列式的对数求一半得到的
    return 0.5f * log(determinant);
}

void PC2Entropy(double& Entropy, int part_num)
{
    // 创建一个共享的PointCloud对象，用于存储读取的完整点云数据
    pcl::PointCloud<PointType>::Ptr full_cloud(new pcl::PointCloud<PointType>);
    
    // 从PCD文件中加载完整的点云数据到`full_cloud`中
    pcl::io::loadPCDFile(file_path, *full_cloud);

    // 创建一个k-d树对象，用于加速点云的邻域搜索
    pcl::KdTreeFLANN<PointType> kdtree;
    
    // 将`full_cloud`点云传递给k-d树，以便进行邻域查询
    kdtree.setInputCloud(full_cloud);
    
    // 用于累加计算熵的变量
    double Entropy_ = 0;

    // 根据`THR_NUM`常量，将点云分成多个部分，计算当前部分的大小
    int partSize = full_cloud->points.size() / THR_NUM;
    
    // 创建一个新的点云对象，用于存储当前部分的点云数据
    pcl::PointCloud<PointType>::Ptr pc(new pcl::PointCloud<PointType>);
    
    // 按照`part_num`选择当前部分的点云数据，将相应的点加入到`pc`中
    for (size_t i = part_num * partSize; i < (part_num + 1) * partSize; i++)
        pc->points.push_back(full_cloud->points[i]);

    // 遍历当前部分的每个点
    for (size_t i = 0; i < pc->points.size(); i++)
    {
        // 定义两个向量，用于存储半径搜索的邻域点索引和它们的平方距离
        std::vector<int> pointIdxRadiusSearch;
        std::vector<float> pointRadiusSquaredDistance;

        // 在k-d树中进行半径搜索，搜索当前点（`pc->points[i]`）周围0.3单位半径内的邻域点
        int numberOfNeighbors = kdtree.radiusSearch(pc->points[i], 0.3, pointIdxRadiusSearch, pointRadiusSquaredDistance);

        // 定义局部熵和局部平面方差变量（平面方差代码被注释掉了）
        double localEntropy = 0;
        double localPlaneVariance = 0;

        // 如果邻域点的数量大于15个，才计算熵
        if (numberOfNeighbors > 15)
        {
            // 创建一个新的点云对象，存储当前点的邻域点
            pcl::PointCloud<PointType>::Ptr localCloud(new pcl::PointCloud<PointType>);
            
            // 将在当前半径内找到的邻域点添加到`localCloud`点云中
            for (size_t iz = 0; iz < pointIdxRadiusSearch.size(); ++iz)
                localCloud->points.push_back(full_cloud->points[pointIdxRadiusSearch[iz]]);

            // 计算当前邻域的熵值
            localEntropy = computeEntropy(localCloud);

            // 可以在这里加入平面方差计算，但当前已被注释掉
            // localPlaneVariance = computePlaneVariance(localCloud);
        }

        // 将当前点的局部熵值累加到总熵值中
        Entropy_ += localEntropy;
    }

    // 计算当前部分的平均熵值
    Entropy = Entropy_ / pc->points.size();

    // 打印输出，表示计算完成
    cout << "complete" << endl;
}

int main(int argc, char** argv)
{
  ros::init(argc, argv, "calculate_MME");
  ros::NodeHandle nh("~");
  
  pcl::PointCloud<PointType>::Ptr full_cloud(new pcl::PointCloud<PointType>);
  pcl::PointCloud<PointType>::Ptr tree_frame(new pcl::PointCloud<PointType>);
  
  double MME = 0;

  nh.getParam("file_path", file_path);
  nh.getParam("THR_NUM", THR_NUM);

  vector<thread*> mthreads(THR_NUM);
  vector<double> Entropys;
  Entropys.resize(THR_NUM);
  
  for(int i = 0; i < THR_NUM; i++)
    mthreads[i] = new thread(PC2Entropy, ref(Entropys[i]), i);
  
  for(int i = 0; i < THR_NUM; i++)
  {
    mthreads[i]->join();
    delete mthreads[i];
  }

  double sum = std::accumulate(std::begin(Entropys), std::end(Entropys), 0.0);  
  double mean =  sum / Entropys.size(); //均值  
  double accum  = 0.0;  
  std::for_each (std::begin(Entropys), std::end(Entropys), [&](const double d)
  {
    accum  += (d-mean)*(d-mean);  
  });  
  double stdev = sqrt(accum/(Entropys.size()-1));
  cout<<"MME mean "<<mean<<" std "<<stdev<<endl;
}