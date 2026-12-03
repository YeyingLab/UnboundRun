using UnrealBuildTool;

public class UnboundRunCapture : ModuleRules
{
    public UnboundRunCapture(ReadOnlyTargetRules Target) : base(Target)
    {
        PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;
        PublicDependencyModuleNames.AddRange(new string[] {
            "Core", "CoreUObject", "Engine", "InputCore", "Json", "JsonUtilities",
            "RenderCore", "RHI", "ImageWrapper", "ImageCore", "Projects", "AnimationCore", "AnimGraphRuntime"
        });
    }
}
