#pragma once
// First-person parkour RGB capture driven by episodes generated outside UE (parkour/pk, Python).
// Each episode JSON holds the rooftop course as primitives (boxes / cylinders with a material role and semantic class)
// and a 48 Hz table of body / camera / limb-joint states. UE only dresses the primitives with the scene's tiling
// materials, poses the mannequin's limbs onto the given joints and renders RGB + semantic ids; the whitebox control
// video is rendered from the same episode data by the lightweight pk renderer (identical at training and inference).
// Episode format v3 adds three lanes, coins, falling rocks and collapsing towers: primitives listed in 'dyn' are spawned as
// movable components and posed every step from their key frames (same interpolation as pk/dynamics.py).
// Enabled with -ParkourCapture -ParkourEpisodes=<dir>. -ParkourDumpSkeleton=<file> writes the mannequin reference
// skeleton (body space) used by pk/rig.py and exits.
#include "CoreMinimal.h"
#include "GameFramework/Actor.h"
#include "Animation/AnimInstance.h"
#include "HAL/ThreadSafeCounter.h"
#include "ParkourCapture.generated.h"

class USceneCaptureComponent2D;class UTextureRenderTarget2D;class USkeletalMeshComponent;class UInstancedStaticMeshComponent;
class UPrimitiveComponent;class UStaticMeshComponent;class UAnimSequence;class UMaterialInterface;class UMaterialInstanceDynamic;class UStaticMesh;class USkeletalMesh;class ACameraActor;
class FJsonObject;class FJsonValue;class AParkourCapture;class UDirectionalLightComponent;class USkyLightComponent;class UTexture;

// Limb aim targets in mesh component space (one per entry of the aim table in the .cpp).
struct FPkPose
{
    bool Valid=false;
    TArray<FVector> Targets;
    UAnimSequence* Fingers=nullptr;float FingerT=0;float HeadScale=.02f;
};

UCLASS(Transient)
class UNBOUNDRUNCAPTURE_API UParkourAnim : public UAnimInstance
{
    GENERATED_BODY()
public:
    UParkourAnim();
    FPkPose Pose;
protected:
    virtual FAnimInstanceProxy* CreateAnimInstanceProxy() override;
    virtual void DestroyAnimInstanceProxy(FAnimInstanceProxy* Proxy) override;
};

// Ticks before the body's skeletal mesh so the state of a step is posed and captured in the same step.
UCLASS()
class UNBOUNDRUNCAPTURE_API AParkourDriver : public AActor
{
    GENERATED_BODY()
public:
    AParkourDriver();
    virtual void Tick(float Dt) override;
    UPROPERTY() TObjectPtr<AParkourCapture> CaptureOwner;
};

struct FPkEpisode
{
    int32 Index=-1,Steps=0,NumJoints=0,Seed=0;double Duration=0;
    TArray<float> Feet,Rot,Cam,Joints,Phase,Lane;TArray<int32> Move,Score;
    TArray<FString> MoveNames;TArray<int32> AimJoint;
};

UCLASS()
class UNBOUNDRUNCAPTURE_API AParkourCapture : public AActor
{
    GENERATED_BODY()
public:
    AParkourCapture();
    virtual void BeginPlay() override;
    virtual void Tick(float Dt) override;
    void PreStep(float Dt);
private:
    UPROPERTY() TObjectPtr<USceneCaptureComponent2D> RGB;
    UPROPERTY() TObjectPtr<USceneCaptureComponent2D> Labels;
    UPROPERTY() TObjectPtr<USceneCaptureComponent2D> Whitebox;
    UPROPERTY() TArray<TObjectPtr<UTextureRenderTarget2D>> Targets;
    UPROPERTY() TObjectPtr<USkeletalMeshComponent> Body;
    UPROPERTY() TObjectPtr<USkeletalMeshComponent> BodyWB;
    UPROPERTY() TObjectPtr<USceneComponent> BodyRoot;
    UPROPERTY() TObjectPtr<AActor> Course;
    UPROPERTY() TObjectPtr<AParkourDriver> Driver;
    UPROPERTY() TObjectPtr<ACameraActor> ViewCam;
    UPROPERTY() TArray<TObjectPtr<UObject>> KeepAlive;
    UPROPERTY() TArray<TObjectPtr<UMaterialInstanceDynamic>> EpisodeMIDs;
    UPROPERTY() TArray<TObjectPtr<UPrimitiveComponent>> WBComps;
    UPROPERTY() TObjectPtr<UMaterialInterface> WhiteMat;
    UPROPERTY() TObjectPtr<UMaterialInstanceDynamic> AppearanceMID;
    UPROPERTY() TObjectPtr<UStaticMesh> Cube;
    UPROPERTY() TObjectPtr<UStaticMesh> Cylinder;
    UPROPERTY() TObjectPtr<UStaticMesh> Sphere;
    // dynamic primitives (coins, falling rocks + debris, collapsing towers): key frames from the episode's 'dyn' table
    UPROPERTY() TArray<TObjectPtr<UStaticMeshComponent>> DynComps;
    TArray<TArray<float>> DynKeys;TArray<float> DynSpin;TArray<FIntPoint> DynVis;
    UPROPERTY() TObjectPtr<UAnimSequence> FingerClip;
    UPROPERTY() TObjectPtr<UDirectionalLightComponent> Sun;
    UPROPERTY() TObjectPtr<USkyLightComponent> SkyLight;
    TArray<TPair<FString,UMaterialInterface*>> Mats;
    TArray<float> MatTile;TArray<bool> MatCC0;
    TArray<int32> WallIdx,RoofIdx,GroundIdx,TrimIdx,DarkIdx,AdIdx,MetalIdx,WoodIdx,RockIdx;
    TMap<FString,TArray<int32>> RolePools;TMap<FString,TArray<FLinearColor>> Palettes;
    UPROPERTY() TObjectPtr<UMaterialInterface> BoxMat;
    UPROPERTY() TObjectPtr<UTexture> WhiteTex;
    FString StyleName;float GlassLit=.25f;
    FPkEpisode Ep;
    // run settings
    FString Directory,EpisodeDir,AppearanceName=TEXT("default"),ModelName,SkinName;
    int32 Width=1280,Height=704,Frames=4800,Warmup=96,SimHz=48,Stride=3,Seed=1,AppearanceSeed=1,Steps=0,Frame=0,SettleLeft=0,CaptureStart=-1;
    int32 JpegQuality=85,WhiteboxQuality=95,MainViewPercent=25,Settle=60,EpStep=0;
    int32 SS=2;bool LookV3=true;float Sharpen=.3f;   // RGB supersampling factor (rendered at SS x SS, box-filtered in linear light) and the v3 render look
    void Downsample(TArray<FColor>& Px);
    double SimStep=1./48,WarmupWallSeconds=20,InitWallTime=0,CompileIdleSince=-1,LastWarmupLog=0,CaptureWallStart=0;
    float Fov=90,BodyScale=1,SunYawJitter=180,WhiteboxExposureBias=-1.5f,SunBaseYaw=0;
    bool Ready=false,Finished=false,EpisodeStart=false,CaptureThisStep=false,HaveSun=false,UEWhitebox=false;
    FThreadSafeCounter PendingWrites;
    FRandomStream AppRng;
    TSharedPtr<FJsonObject> AppearanceJSON;
    TMap<FString,int32> MoveFrames;
    FVector CamLoc=FVector::ZeroVector;FRotator CamRot=FRotator::ZeroRotator;
    void Fail(const FString& Reason);
    void Initialize();
    void LoadAssets();
    void HideScene();
    void SetupCaptures();
    void SetupAppearance();
    bool SetupBody(const FString& Model,float Scale,int32 Skin);
    bool LoadEpisode(int32 Index);
    void ClearCourse();
    void ApplyStep(int32 S);
    void ApplyDyn(int32 S);
    UMaterialInterface* GoldMat();
    UMaterialInterface* RockMat(FRandomStream& R);
    void Capture(bool Write);
    void EpisodeSun(FRandomStream& R);
    void DumpSkeleton(const FString& Path);
    UMaterialInterface* MatFor(const TArray<int32>& Pool,FRandomStream& R,float TexScale,float TintVar,float Rough=.8f,float Emissive=0);
    UMaterialInterface* RoleMat(const FString& RoleName,FRandomStream& R);
};
