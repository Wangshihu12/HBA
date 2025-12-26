#ifndef HBA_HPP
#define HBA_HPP

#include <thread>
#include <fstream>
#include <iomanip>
#include <Eigen/Sparse>
#include <Eigen/Eigenvalues>
#include <Eigen/SparseCholesky>
#include <visualization_msgs/Marker.h>
#include <visualization_msgs/MarkerArray.h>

#include <gtsam/geometry/Pose3.h>
#include <gtsam/slam/PriorFactor.h>
#include <gtsam/slam/BetweenFactor.h>
#include <gtsam/nonlinear/Values.h>
#include <gtsam/nonlinear/ISAM2.h>

#include "mypcl.hpp"
#include "tools.hpp"
#include "ba.hpp"

class LAYER
{
public:
  // 类的成员变量定义
  // 用于存储与层（layer）相关的参数
  int pose_size, layer_num, max_iter, part_length, left_size, left_h_size, j_upper, tail, thread_num,
    gap_num, last_win_size, left_gap_num;
  
  // 数据相关的参数
  double downsample_size, voxel_size, eigen_ratio, reject_ratio;
  
  // 数据路径，存储与路径相关的参数
  std::string data_path;
  
  // 存储与位姿（pose）相关的向量
  vector<mypcl::pose> pose_vec;
  
  // 存储线程对象的向量，负责并行计算
  std::vector<thread*> mthreads;
  
  // 存储内存消耗的向量
  std::vector<double> mem_costs;

  // 存储海森矩阵（Hessians）的向量
  std::vector<VEC(6)> hessians;
  
  // 存储点云数据的向量
  std::vector<pcl::PointCloud<PointType>::Ptr> pcds;

  // 默认构造函数
  LAYER()
  {
    // 默认初始化一些常量和参数值
    pose_size = 0;
    layer_num = 1;    // 层编号，即层数
    max_iter = 10;
    downsample_size = 0.1;
    voxel_size = 4.0;
    eigen_ratio = 0.1;
    reject_ratio = 0.05;
    
    // 初始化为空的容器
    pose_vec.clear(); 
    mthreads.clear(); 
    pcds.clear();
    hessians.clear(); 
    mem_costs.clear();
  }

  // 初始化存储空间，按层数划分内存
  void init_storage(int total_layer_num_)
  {
    // 初始化线程数量对应的内存和线程对象
    mthreads.resize(thread_num);
    mem_costs.resize(thread_num);

    // 初始化点云数据存储
    pcds.resize(pose_size);
    pose_vec.resize(pose_size);

    // 如果是完整海森矩阵（FULL_HESS），则根据层号来决定海森矩阵的大小
    #ifdef FULL_HESS
    if(layer_num < total_layer_num_)
    {
      // 如果层数小于总层数，计算海森矩阵的大小
      int hessian_size = (thread_num-1)*(WIN_SIZE-1)*WIN_SIZE/2*part_length;
      hessian_size += (WIN_SIZE-1)*WIN_SIZE/2*left_gap_num;
      if(tail > 0) hessian_size += (last_win_size-1)*last_win_size/2;
      hessians.resize(hessian_size);
      printf("hessian_size: %d\n", hessian_size);
    }
    else
    {
      // 否则根据 pose_size 计算海森矩阵的大小
      int hessian_size = pose_size*(pose_size-1)/2;
      hessians.resize(hessian_size);
      printf("hessian_size: %d\n", hessian_size);
    }
    #endif

    // 初始化内存消耗（每个线程的内存使用）
    for(int i = 0; i < thread_num; i++)
      mem_costs.push_back(0);
  }

  // 初始化其他计算参数，设置层级、线程数、窗口大小等
  void init_parameter(int pose_size_ = 0)
  {
    // 根据层数来初始化 pose_size（总的位姿数量）
    if(layer_num == 1)
      pose_size = pose_vec.size();
    else
      pose_size = pose_size_;

    // 计算与窗口大小（WIN_SIZE）相关的变量
    tail = (pose_size - WIN_SIZE) % GAP;   // 计算尾部的大小
    gap_num = (pose_size - WIN_SIZE) / GAP; // 计算gap的数量
    last_win_size = pose_size - GAP * (gap_num+1); // 最后一块窗口的大小
    
    // 计算每个线程处理的数据量
    part_length = ceil((gap_num+1)/double(thread_num));
    
    // 如果数据量不均匀，则调整每个线程处理的量
    if(gap_num-(thread_num-1)*part_length < 0) part_length = floor((gap_num+1)/double(thread_num));

    // 计算剩余的数据量
    while(part_length == 0 || (gap_num-(thread_num-1)*part_length+1)/double(part_length) > 2)
    {
      thread_num -= 1;  // 如果每个线程处理的数据量太大，则减少线程数
      part_length = ceil((gap_num+1)/double(thread_num));
      if(gap_num-(thread_num-1)*part_length < 0) part_length = floor((gap_num+1)/double(thread_num));
    }
    left_gap_num = gap_num-(thread_num-1)*part_length+1;

    // 计算不同的变量，处理窗口的剩余部分
    if(tail == 0)
    {
      left_size = (gap_num-(thread_num-1)*part_length+1)*WIN_SIZE;
      left_h_size = (gap_num-(thread_num-1)*part_length)*GAP+WIN_SIZE-1;
      j_upper = gap_num-(thread_num-1)*part_length+1;
    }
    else
    {
      left_size = (gap_num-(thread_num-1)*part_length+1)*WIN_SIZE+GAP+tail;
      left_h_size = (gap_num-(thread_num-1)*part_length+1)*GAP+last_win_size-1;
      j_upper = gap_num-(thread_num-1)*part_length+2;
    }

    // 打印参数初始化结果
    printf("init parameter:\n");
    printf("layer_num %d | thread_num %d | pose_size %d | max_iter %d | part_length %d | gap_num %d | last_win_size %d | "
      "left_gap_num %d | tail %d | left_size %d | left_h_size %d | j_upper %d | "
      "downsample_size %f | voxel_size %f | eigen_ratio %f | reject_ratio %f\n",
      layer_num, thread_num, pose_size, max_iter, part_length, gap_num, last_win_size,
      left_gap_num, tail, left_size, left_h_size, j_upper,
      downsample_size, voxel_size, eigen_ratio, reject_ratio);
  }
};

class HBA
{
public:
  int thread_num, total_layer_num;  // 线程数和总层数
  std::vector<LAYER> layers;  // 存储多个层次的 LAYER 数据
  std::string data_path;  // 数据路径，用于读取和保存数据

  // 构造函数，初始化所有层的信息
  HBA(int total_layer_num_, std::string data_path_, int thread_num_)
  {
    total_layer_num = total_layer_num_;  // 设置总层数
    thread_num = thread_num_;  // 设置线程数
    data_path = data_path_;  // 设置数据路径

    layers.resize(total_layer_num);  // 根据总层数调整 layers 的大小
    for(int i = 0; i < total_layer_num; i++)
    {
      layers[i].layer_num = i+1;  // 设置层编号
      layers[i].thread_num = thread_num;  // 设置每层的线程数
    }

    layers[0].data_path = data_path;  // 设置第一个层的路径
    layers[0].pose_vec = mypcl::read_pose(data_path + "pose.json");  // 读取初始位姿
    layers[0].init_parameter();  // 初始化第一个层的参数
    layers[0].init_storage(total_layer_num);  // 初始化存储，传递总层数

    // 初始化后续层的数据
    for(int i = 1; i < total_layer_num; i++)
    {
      int pose_size_ = (layers[i-1].thread_num-1)*layers[i-1].part_length;  // 计算上一层的 pose 数量
      pose_size_ += layers[i-1].tail == 0 ? layers[i-1].left_gap_num : (layers[i-1].left_gap_num + 1);  // 根据尾部调整
      layers[i].init_parameter(pose_size_);  // 初始化参数，指定本层的 pose 数量
      layers[i].init_storage(total_layer_num);  // 初始化存储，传递总层数
      layers[i].data_path = layers[i-1].data_path + "process1/";  // 设置当前层的数据路径
    }
    printf("HBA init done!\n");  // 初始化完成提示
  }

  // 更新下一层的状态
  void update_next_layer_state(int cur_layer_num)
  {
    for(int i = 0; i < layers[cur_layer_num].thread_num; i++)  // 遍历当前层的线程数
      if(i < layers[cur_layer_num].thread_num-1)  // 如果不是最后一个线程
        for(int j = 0; j < layers[cur_layer_num].part_length; j++)  // 遍历当前层的每个部分
        {
          int index = (i * layers[cur_layer_num].part_length + j) * GAP;  // 计算索引
          layers[cur_layer_num+1].pose_vec[i*layers[cur_layer_num].part_length+j] = layers[cur_layer_num].pose_vec[index];  // 更新下一层的位姿
        }
      else  // 最后一个线程
        for(int j = 0; j < layers[cur_layer_num].j_upper; j++)  // 遍历最后部分
        {
          int index = (i * layers[cur_layer_num].part_length + j) * GAP;  // 计算索引
          layers[cur_layer_num+1].pose_vec[i*layers[cur_layer_num].part_length+j] = layers[cur_layer_num].pose_vec[index];  // 更新下一层的位姿
        }
  }

  // 执行位姿图优化
  void pose_graph_optimization()
  {
    // 初始化顶层（上层）和底层（初始化层）的位姿和协方差
    std::vector<mypcl::pose> upper_pose, init_pose;
    upper_pose = layers[total_layer_num-1].pose_vec;  // 获取最顶层的位姿
    init_pose = layers[0].pose_vec;  // 获取初始层的位姿
    std::vector<VEC(6)> upper_cov, init_cov;
    upper_cov = layers[total_layer_num-1].hessians;  // 获取顶层的协方差
    init_cov = layers[0].hessians;  // 获取初始层的协方差

    int cnt = 0;
    gtsam::Values initial;  // GTSAM 的初始值
    gtsam::NonlinearFactorGraph graph;  // 非线性因子图
    gtsam::Vector Vector6(6);  // 用于存储噪声模型的 6D 向量
    Vector6 << 1e-6, 1e-6, 1e-6, 1e-8, 1e-8, 1e-8;  // 设置噪声模型的方差（六个分量）
    gtsam::noiseModel::Diagonal::shared_ptr priorModel = gtsam::noiseModel::Diagonal::Variances(Vector6);  // 创建噪声模型
    
    // 为第一个位姿添加先验因子
    initial.insert(0, gtsam::Pose3(gtsam::Rot3(init_pose[0].q.toRotationMatrix()), gtsam::Point3(init_pose[0].t)));
    graph.add(gtsam::PriorFactor<gtsam::Pose3>(0, gtsam::Pose3(gtsam::Rot3(init_pose[0].q.toRotationMatrix()),
                                                               gtsam::Point3(init_pose[0].t)), priorModel));
    
    // 对每一对位姿添加之间的约束（根据协方差矩阵）
    for(uint i = 0; i < init_pose.size(); i++)
    {
      if(i > 0) initial.insert(i, gtsam::Pose3(gtsam::Rot3(init_pose[i].q.toRotationMatrix()), gtsam::Point3(init_pose[i].t)));  // 插入新的位姿
      
      // 在合适的间隔添加位姿之间的约束（GAP 步长）
      if(i % GAP == 0 && cnt < init_cov.size())
        for(int j = 0; j < WIN_SIZE - 1; j++)
          for(int k = j + 1; k < WIN_SIZE; k++)
          {
            if(i + j + 1 >= init_pose.size() || i + k >= init_pose.size()) break;

            cnt++;
            if(init_cov[cnt - 1].norm() < 1e-20) continue;  // 如果协方差太小，跳过

            // 计算两个位姿之间的变换
            Eigen::Vector3d t_ab = init_pose[i + j].t;
            Eigen::Matrix3d R_ab = init_pose[i + j].q.toRotationMatrix();
            t_ab = R_ab.transpose() * (init_pose[i + k].t - t_ab);
            R_ab = R_ab.transpose() * init_pose[i + k].q.toRotationMatrix();
            gtsam::Rot3 R_sam(R_ab);
            gtsam::Point3 t_sam(t_ab);
            
            // 根据协方差设置噪声模型
            Vector6 << fabs(1.0 / init_cov ), fabs(1.0 / init_cov ), fabs(1.0 / init_cov ),
                       fabs(1.0 / init_cov ), fabs(1.0 / init_cov ), fabs(1.0 / init_cov );
            gtsam::noiseModel::Diagonal::shared_ptr odometryNoise = gtsam::noiseModel::Diagonal::Variances(Vector6);

            // 添加因子
            gtsam::NonlinearFactor::shared_ptr factor(new gtsam::BetweenFactor<gtsam::Pose3>(i + j, i + k, gtsam::Pose3(R_sam, t_sam),
                                                      odometryNoise));
            graph.push_back(factor);
          }
    }

    // 处理上层的位姿之间的约束
    int pose_size = upper_pose.size();
    cnt = 0;
    for(int i = 0; i < pose_size - 1; i++)
      for(int j = i + 1; j < pose_size; j++)
      {
        cnt++;
        if(upper_cov[cnt - 1].norm() < 1e-20) continue;  // 如果协方差太小，跳过

        // 计算两个位姿之间的变换
        Eigen::Vector3d t_ab = upper_pose[i].t;
        Eigen::Matrix3d R_ab = upper_pose[i].q.toRotationMatrix();
        t_ab = R_ab.transpose() * (upper_pose[j].t - t_ab);
        R_ab = R_ab.transpose() * upper_pose[j].q.toRotationMatrix();
        gtsam::Rot3 R_sam(R_ab);
        gtsam::Point3 t_sam(t_ab);

        // 根据协方差设置噪声模型
        Vector6 << fabs(1.0 / upper_cov ), fabs(1.0 / upper_cov ), fabs(1.0 / upper_cov ),
                   fabs(1.0 / upper_cov ), fabs(1.0 / upper_cov ), fabs(1.0 / upper_cov );
        gtsam::noiseModel::Diagonal::shared_ptr odometryNoise = gtsam::noiseModel::Diagonal::Variances(Vector6);

        // 添加因子
        gtsam::NonlinearFactor::shared_ptr factor(new gtsam::BetweenFactor<gtsam::Pose3>(i * pow(GAP, total_layer_num - 1),
                                                  j * pow(GAP, total_layer_num - 1), gtsam::Pose3(R_sam, t_sam), odometryNoise));
        graph.push_back(factor);
      }

    // 初始化 ISAM2 优化器并进行优化
    gtsam::ISAM2Params parameters;
    parameters.relinearizeThreshold = 0.01;
    parameters.relinearizeSkip = 1;
    gtsam::ISAM2 isam(parameters);  // 创建 ISAM2 优化器
    isam.update(graph, initial);  // 更新图和初始值
    isam.update();  // 执行优化

    // 获取优化结果
    gtsam::Values results = isam.calculateEstimate();
    cout << "vertex size " << results.size() << endl;

    // 更新位姿
    for(uint i = 0; i < results.size(); i++)
    {
      gtsam::Pose3 pose = results.at(i).cast<gtsam::Pose3>();  // 获取位姿结果
      assign_qt(init_pose[i].q, init_pose[i].t, Eigen::Quaterniond(pose.rotation().matrix()), pose.translation());  // 更新位姿
    }
    
    // 将优化后的位姿写回数据文件
    mypcl::write_pose(init_pose, data_path);
    printf("pgo complete\n");  // 输出优化完成提示
  }
};

#endif